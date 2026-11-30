"""Shim for ``threestudio.models.prompt_processors.stable_diffusion_prompt_processor``.

``reason_seg.py`` imports ``StableDiffusionPromptProcessor`` but never
instantiates it (REALM uses the MLLM agent for reasoning, and a separate
guidance module for the optional editing stage, which is commented out).
Only the symbol needs to exist for the import graph to resolve.
"""


class StableDiffusionPromptProcessor:
    """Placeholder for threestudio's Stable Diffusion prompt processor."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "The real threestudio StableDiffusionPromptProcessor is required for "
            "text-guided editing; install the upstream threestudio project to "
            "enable it."
        )
