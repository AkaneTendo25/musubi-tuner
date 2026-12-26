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
- `--use_pinned_memory_for_block_swap`: Pinned host RAM appears as shared GPU memory in Windows Task Manager. Benchmark transfers with and without pinning on your system.
- `--block_swap_h2d_only`: Use H2D-only block swap (frozen base weights). See [H2D-only Block Swap](#h2d-only-block-swap--h2dのみのブロックスワップ).
- `--block_swap_ring_size N`: GPU buffers for H2D-only streaming or the H3 dense trainable ring. The default is `2`.
- `--block_swap_pin_pool_blocks N`: H3 blocks per pinned allocation (minimum and default `1`). Larger pools require pinned block-level H2D-only swap or the dense trainable ring.

<details>
<summary>日本語</summary>

- `--blocks_to_swap N`: CPUにオフロードするブロック数。デフォルトはなし（無効）。
- `--use_pinned_memory_for_block_swap`: ピン留めしたホストRAMはWindowsのタスク マネージャーで共有GPUメモリとして表示されます。ピン留めの有無で転送速度を比較してください。
- `--block_swap_h2d_only`: H2Dのみのブロックスワップを使用します（ベースの重みが凍結されている場合）。[H2Dのみのブロックスワップ](#h2d-only-block-swap--h2dのみのブロックスワップ)を参照してください。
- `--block_swap_ring_size N`: H2D専用転送またはH3の全パラメータ学習用リングのGPUバッファ数です。既定値は`2`です。
- `--block_swap_pin_pool_blocks N`: H3のピン留めメモリを一括確保するブロック数です。最小値と既定値は`1`です。2以上には、ピン留めしたブロック単位のH2D専用転送または全パラメータ学習用リングが必要です。

</details>

## H2D-only Block Swap / H2Dのみのブロックスワップ

H2D-only block swap (`--block_swap_h2d_only`) streams weights for **frozen-base training** (LoRA / LoHa / LoKr, where the base model weights are not updated).

**H2D-only swap requires a CUDA device.**

Classic swap copies a block back to the CPU (D2H) as it loads the next block onto the GPU (H2D). For frozen weights, H2D-only keeps the original CPU copy and skips the return transfer. If GPU computation covers the transfer time, swapping can leave step time unchanged. Compare step times after warmup at the same batch size and resolution.

**Requirements:**

- **Frozen base weights only** (LoRA / LoHa / LoKr). It cannot be used for full fine-tuning; the trainer stops with an error if a trainable base weight is detected.
- **Training requires `--gradient_checkpointing`.** Recomputing reloads each block's weights after the GPU buffers have been reused.

**`--block_swap_ring_size`** controls how many GPU buffers stream the swapped blocks. `2` (default) overlaps the transfer of the next block with computation on the current one. `1` uses the least VRAM but removes the overlap.

[MiniMax H3](./minimax_h3.md#memory-and-speed) supports `--block_swap_granularity layer` only for frozen-base H2D-only training. Pinned block streaming can split allocations automatically to reduce padding at pool size `1`. Dense full fine-tuning requires `block` granularity and backward-capable transfers. Its `--block_swap_trainable_ring` writes updated weights back to the CPU.

<details>
<summary>日本語</summary>

H2Dのみのブロックスワップ（`--block_swap_h2d_only`）は、**ベース凍結の学習**（LoRA / LoHa / LoKr。ベースモデルの重みを更新しない学習）向けの転送方式です。

**H2D専用転送にはCUDAデバイスが必要です。**

従来のブロックスワップは、次のブロックをGPUに転送（H2D）しながら、使用済みのブロックをCPUに書き戻します（D2H）。H2D-onlyは凍結した重みの元のコピーをCPUに保持し、書き戻しを省きます。転送がGPUの計算中に完了すれば、ステップ時間が変わらない場合があります。同じバッチサイズと解像度で、ウォームアップ後のステップ時間を比較してください。

**要件:**

- **ベース凍結の重みのみ**（LoRA / LoHa / LoKr）。フルファインチューニングでは使用できません。学習可能なベース重みが検出されると、エラーで停止します。
- **学習には`--gradient_checkpointing`が必要です。** GPUバッファの再利用後、再計算時に各ブロックの重みを読み直します。

**`--block_swap_ring_size`** は、スワップするブロックをストリーミングするGPUバッファの数を制御します。`2`（デフォルト）は次ブロックの転送を現ブロックの計算とオーバーラップさせます。`1`はVRAM使用量が最小ですがオーバーラップがなくなります。

[MiniMax H3](./minimax_h3.md#memory-and-speed)の`--block_swap_granularity layer`はベース凍結時のH2D専用学習でのみ使用できます。ブロック単位のピン留めでプールサイズが`1`の場合、余白を減らせるときは割り当てを自動分割します。全パラメータ学習では`block`単位で逆伝播に対応した転送が必要です。`--block_swap_trainable_ring`は更新した重みをCPUに書き戻します。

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
