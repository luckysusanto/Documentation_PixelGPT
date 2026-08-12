#!/usr/bin/env python3
"""
Verify a PixelGPT environment.

Checks imports in dependency order and, critically, actually renders a test
image. Import success alone is not enough: pygobject can import while the
underlying Pango libraries are missing or mismatched, and the failure only
surfaces at render time.

Usage:
    python verify_env.py
"""

import sys

PASS, FAIL, WARN = "[ok]", "[FAIL]", "[warn]"

results = []


def check(name, fn, required=True):
    """Run a check, record the outcome, keep going on failure."""
    try:
        detail = fn()
        print(f"{PASS} {name}" + (f" ({detail})" if detail else ""))
        results.append((name, True, required))
        return True
    except Exception as e:
        tag = FAIL if required else WARN
        print(f"{tag} {name}: {type(e).__name__}: {e}")
        results.append((name, False, required))
        return False


def main():
    print("=" * 60)
    print("PixelGPT environment check")
    print("=" * 60)
    print(f"Python {sys.version.split()[0]}\n")

    # --- Core numerics ---
    print("--- core ---")
    check("numpy", lambda: __import__("numpy").__version__)
    check("torch", lambda: __import__("torch").__version__)

    def cuda_info():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available (fine for CPU-only work)")
        return f"{torch.cuda.device_count()} device(s), {torch.version.cuda}"

    check("CUDA", cuda_info, required=False)

    # --- HuggingFace stack ---
    print("\n--- huggingface ---")
    check("transformers", lambda: __import__("transformers").__version__)
    check("datasets", lambda: __import__("datasets").__version__)
    check("tokenizers", lambda: __import__("tokenizers").__version__)
    check("sentencepiece", lambda: __import__("sentencepiece").__version__)

    # --- Rendering stack: the fragile part ---
    print("\n--- rendering (the part that usually breaks) ---")
    check("pycairo", lambda: __import__("cairo").version)

    def check_gi():
        import gi
        gi.require_version("Pango", "1.0")
        gi.require_version("PangoCairo", "1.0")
        from gi.repository import Pango, PangoCairo  # noqa: F401
        return "Pango + PangoCairo bindings resolved"

    gi_ok = check("pygobject / Pango", check_gi)

    check("manimpango", lambda: __import__("manimpango").__version__)
    check("fontTools", lambda: __import__("fontTools").version)
    check("PIL", lambda: __import__("PIL").__version__)
    check("pygame", lambda: __import__("pygame").version.ver, required=False)
    check("cv2", lambda: __import__("cv2").__version__, required=False)

    # --- The real test: actually render something ---
    print("\n--- render smoke test ---")
    if gi_ok:
        def render_test():
            import cairo
            import gi
            gi.require_version("Pango", "1.0")
            gi.require_version("PangoCairo", "1.0")
            from gi.repository import Pango, PangoCairo

            surface = cairo.ImageSurface(cairo.FORMAT_RGB24, 256, 32)
            context = cairo.Context(surface)
            context.set_source_rgb(1, 1, 1)
            context.paint()
            context.set_source_rgb(0, 0, 0)

            layout = PangoCairo.create_layout(context)
            layout.set_font_description(Pango.FontDescription("Sans 10"))
            layout.set_text("Hello pixels", -1)
            PangoCairo.show_layout(context, layout)

            width, _ = layout.get_pixel_size()
            if width <= 0:
                raise RuntimeError("layout produced zero width - no usable font?")
            return f"rendered {width}px wide"

        check("PangoCairo renders text", render_test)
    else:
        print(f"{FAIL} PangoCairo renders text: skipped, bindings unavailable")
        results.append(("PangoCairo renders text", False, True))

    # --- Optional extras ---
    print("\n--- optional ---")
    check("wandb", lambda: __import__("wandb").__version__, required=False)
    check("flash_attn", lambda: __import__("flash_attn").__version__, required=False)

    # --- Summary ---
    print("\n" + "=" * 60)
    hard_failures = [n for n, ok, req in results if not ok and req]
    soft_failures = [n for n, ok, req in results if not ok and not req]

    if soft_failures:
        print(f"Optional, not installed: {', '.join(soft_failures)}")

    if hard_failures:
        print(f"FAILED ({len(hard_failures)}): {', '.join(hard_failures)}")
        print("\nEnvironment is not usable yet.")
        return 1

    print("All required checks passed.")
    print("\nRecord your versions in VERIFY.md so others can compare.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
