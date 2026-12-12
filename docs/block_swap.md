# Block Swap (CPU Offloading) / ブロックスワップ（CPUオフロード）

## Overview / 概要

Block swap keeps some transformer weights in host RAM and transfers them to the GPU as needed. Transfers can overlap computation. Step time depends on the workload, interconnect and number of streamed blocks.

Enable it with `--blocks_to_swap N`, which offloads `N` blocks to CPU. A larger `N` saves more VRAM but uses more main RAM and may slow things down. The maximum value of `N` and the recommended VRAM/RAM amounts are architecture-specific; see each architecture's documentation (e.g. [HunyuanVideo](./hunyuan_video.md), [Wan](./wan.md), [Qwen-Image](./qwen_image.md)).

(The idea of block swap is based on the implementation by 2kpr. Thanks again to 2kpr.)

<details>
<summary>日本語</summary>

ブロックスワップは一部の重みをメインRAMに置き、必要に応じてGPUに転送します。転送と計算は並行できるため、ステップ時間への影響は処理内容、接続方式、転送するブロック数によって異なります。

`--blocks_to_swap N`で有効化し、`N`個のブロックをCPUにオフロードします。`N`を大きくするほどVRAMを節約できますが、メインRAMの使用量が増え、速度が低下する場合があります。`N`の最大値や推奨VRAM/RAM量はアーキテクチャごとに異なるため、各アーキテクチャのドキュメント（[HunyuanVideo](./hunyuan_video.md)、[Wan](./wan.md)、[Qwen-Image](./qwen_image.md)など）を参照してください。

（block swapのアイデアは2kpr氏の実装に基づくものです。2kpr氏にあらためて感謝します。）

</details>

## Command-Line Options / コマンドラインオプション

- `--blocks_to_swap N`: Number of blocks to offload to CPU. Default: none (disabled).
- `--use_pinned_memory_for_block_swap`: Use pinned (page-locked) host memory for the swapped weights. This can speed up CPU↔GPU transfer, but increases shared VRAM usage on Windows. Whether it helps depends on your system (available main RAM and VRAM); in some environments not specifying it is faster.
- `--block_swap_h2d_only`: Use H2D-only block swap (frozen base weights). See [H2D-only Block Swap](#h2d-only-block-swap--h2dのみのブロックスワップ).
- `--block_swap_ring_size N`: (used with `--block_swap_h2d_only`) Number of GPU ring buffers for streamed blocks. `2` (default) = double buffering (one block being computed on while the next is prefetched); `1` = minimal VRAM but no transfer/compute overlap.

<details>
<summary>日本語</summary>

- `--blocks_to_swap N`: CPUにオフロードするブロック数。デフォルトはなし（無効）。
- `--use_pinned_memory_for_block_swap`: スワップする重みにピン留め（ページロック）メモリを使用します。CPU↔GPU間の転送が高速化される場合がありますが、Windowsでは共有VRAM使用量が増加します。効果はシステム構成（利用可能なメインRAMとVRAM）に依存し、環境によっては指定しないほうが高速です。
- `--block_swap_h2d_only`: H2Dのみのブロックスワップを使用します（ベースの重みが凍結されている場合）。[H2Dのみのブロックスワップ](#h2d-only-block-swap--h2dのみのブロックスワップ)を参照してください。
- `--block_swap_ring_size N`:（`--block_swap_h2d_only`と併用）ストリーミング用GPUリングバッファの数。`2`（デフォルト）でダブルバッファ（1つのブロックを計算しつつ次をプリフェッチ）、`1`で最小VRAM（ただし転送と計算のオーバーラップなし）。

</details>

## H2D-only Block Swap / H2Dのみのブロックスワップ

H2D-only block swap (`--block_swap_h2d_only`) is an optimized mode for **frozen-base training** (LoRA / LoHa / LoKr, where the base model weights are not updated).

**※Currently this implementation is only available for CUDA-based architectures.**

Classic swap copies a block back to the CPU (D2H) as it loads the next block onto the GPU (H2D). For frozen weights, H2D-only keeps the original CPU copy and skips the return transfer. If GPU computation covers the transfer time, swapping can leave step time unchanged. Compare step times after warmup at the same batch size and resolution.

**Requirements:**

- **Frozen base weights only** (LoRA / LoHa / LoKr). It cannot be used for full fine-tuning; the trainer stops with an error if a trainable base weight is detected.
- **`--gradient_checkpointing` is required for training.** Without it, training fails during the backward pass with an autograd error such as `one of the variables needed for gradient computation has been modified by an inplace operation ... version N; expected version M`. H2D-only streams weights into a small, reused GPU ring buffer; gradient checkpointing re-reads each weight at recompute time, which keeps autograd's version tracking consistent. The trainer checks this up front and reports an actionable message, so a missing `--gradient_checkpointing` is caught immediately rather than as the opaque error above.

**`--block_swap_ring_size`** controls how many GPU buffers stream the swapped blocks. `2` (default) overlaps the transfer of the next block with computation on the current one. `1` uses the least VRAM but removes the overlap; combined with `--fp8_base` this is a good minimal-memory configuration.

[MiniMax H3](./minimax_h3.md#memory-and-speed) can stream whole blocks or individual Linear layers with `--block_swap_granularity block` or `layer`. With pinned block streaming, H3 automatically splits weights when that reduces allocation padding. Explicit `--block_swap_pin_pool_blocks N` with `N > 1` uses pooled allocations instead.

<details>
<summary>日本語</summary>

H2Dのみのブロックスワップ（`--block_swap_h2d_only`）は、**ベース凍結の学習**（LoRA / LoHa / LoKr。ベースモデルの重みを更新しない学習）向けに最適化したモードです。

**※現在の実装はCUDAベースのアーキテクチャでのみ利用可能です。**

従来のブロックスワップは、次のブロックをGPUに転送（H2D）しながら、使用済みのブロックをCPUに書き戻します（D2H）。H2D-onlyは凍結した重みの元のコピーをCPUに保持し、書き戻しを省きます。転送がGPUの計算中に完了すれば、ステップ時間が変わらない場合があります。同じバッチサイズと解像度で、ウォームアップ後のステップ時間を比較してください。

**要件:**

- **ベース凍結の重みのみ**（LoRA / LoHa / LoKr）。フルファインチューニングでは使用できません。学習可能なベース重みが検出されると、エラーで停止します。
- **学習時は`--gradient_checkpointing`が必須です。** 指定しないと、バックワードパスで`one of the variables needed for gradient computation has been modified by an inplace operation ... version N; expected version M`のようなautogradエラーで失敗します。H2D-onlyは重みを小さな再利用GPUリングバッファへストリーミングしますが、gradient checkpointingは再計算時に各重みを読み直すため、autogradのversion管理が整合します。学習側で事前にチェックし分かりやすいメッセージを表示するので、`--gradient_checkpointing`の付け忘れは上記の難解なエラーではなく即座に検出されます。

**`--block_swap_ring_size`** は、スワップするブロックをストリーミングするGPUバッファの数を制御します。`2`（デフォルト）は次ブロックの転送を現ブロックの計算とオーバーラップさせます。`1`はVRAM使用量が最小ですがオーバーラップがなくなります。`--fp8_base`と組み合わせると最小メモリ構成として有効です。

[MiniMax H3](./minimax_h3.md#memory-and-speed)では `--block_swap_granularity` で `block` または `layer` を選べます。ブロック単位のピン留め時は、割り当ての余白を減らせる場合に重みを自動分割します。`--block_swap_pin_pool_blocks N` で2以上を指定した場合は複数ブロックをまとめて確保します。

</details>

## Inference / 推論

`minimax_h3_generate_video.py` supports `--block_swap_h2d_only` with `--blocks_to_swap`. Inference does not require gradient checkpointing. Other generators may only implement classic swap. Check the generator’s `--help`.

<details>
<summary>日本語</summary>

`minimax_h3_generate_video.py` は `--blocks_to_swap` と `--block_swap_h2d_only` の併用に対応しています。推論時は勾配チェックポイントが不要です。他の生成スクリプトの対応状況は `--help` で確認してください。

</details>

## Notes / 補足

- **torch.compile:** Block swap is compatible with `--compile`, but when block swap is active the speed benefit of compilation is limited, because the swapped Linear layers are excluded from compilation. See [Using torch.compile](./torch_compile.md).
- **Main RAM:** Block swap holds the offloaded blocks in main RAM, and `--use_pinned_memory_for_block_swap` makes that memory page-locked. Larger `--blocks_to_swap` increases main RAM usage; see each architecture's documentation for recommended amounts.

<details>
<summary>日本語</summary>

- **torch.compile:** ブロックスワップは`--compile`と併用できますが、ブロックスワップが有効なときはコンパイルによる高速化の効果は限定的です（スワップ対象のLinear層がコンパイルから除外されるため）。[torch.compileの使用方法](./torch_compile.md)を参照してください。
- **メインRAM:** ブロックスワップはオフロードしたブロックをメインRAMに保持し、`--use_pinned_memory_for_block_swap`を指定するとそのメモリがページロックされます。`--blocks_to_swap`を大きくするとメインRAM使用量が増えます。推奨量は各アーキテクチャのドキュメントを参照してください。

</details>
