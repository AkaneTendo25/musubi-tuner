"""Musubi LoRA for the native Kandinsky S2V (not Kandinsky 6) DiT."""

from musubi_tuner.networks import lora


TARGET_MODULES = ["TransformerTextEncoderBlock", "TransformerAudioEncoderBlock", "TransformerDecoderBlock"]


def create_arch_network(multiplier, network_dim, network_alpha, vae, text_encoders, unet, neuron_dropout=None, **kwargs):
    network = lora.create_network(
        TARGET_MODULES,
        "lora_unet",
        multiplier,
        network_dim,
        network_alpha,
        vae,
        text_encoders,
        unet,
        neuron_dropout=neuron_dropout,
        exclude_patterns=[r".*modulation.*"],
        **kwargs,
    )
    if not network.unet_loras:
        raise ValueError("No Kandinsky S2V LoRA targets found; use the native S2V DiT")
    return network


def create_arch_network_from_weights(multiplier, weights_sd, text_encoders=None, unet=None, for_inference=False, **kwargs):
    return lora.create_network_from_weights(None, multiplier, weights_sd, text_encoders, unet, for_inference, **kwargs)
