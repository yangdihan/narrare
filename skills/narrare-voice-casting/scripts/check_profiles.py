"""Check the Owner catalog against the registered Qwen prompt files."""

import argparse
import json
from pathlib import Path, PureWindowsPath

SKILL = Path(__file__).resolve().parents[1]
REFERENCES = SKILL / "references"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    args = parser.parse_args()

    catalog = read_json(REFERENCES / "voice_casting_profiles.json")
    bindings = read_json(REFERENCES / "voice_casting_bindings.json")
    voices = catalog["voices"]
    names = {voice["voice_name"] for voice in voices}
    if len(voices) != catalog["voice_count"] or len(names) != len(voices):
        raise SystemExit("Owner catalog count or voice-name uniqueness mismatch")
    if names != bindings.keys():
        raise SystemExit("Owner catalog and binding names differ")
    registered = read_json(args.inventory)["profiles"]
    inventory = {profile["profile_id"]: profile for profile in registered}
    if len(inventory) != len(registered):
        raise SystemExit("Inventory contains duplicate profile IDs")

    used_prompts = set()
    pending = []
    for voice in voices:
        name = voice["voice_name"]
        binding = bindings[name]
        profile = inventory.get(binding["profile_id"])
        filename = binding["prompt_filename"]
        if profile is None or PureWindowsPath(profile["prompt_path"]).name != filename:
            raise SystemExit(f"{name}: inventory binding does not match {filename}")
        prompt = args.inventory.parent / "prompts" / filename
        if not prompt.is_file() or prompt.suffix != ".pt" or prompt.resolve() in used_prompts:
            raise SystemExit(f"{name}: missing or duplicate prompt {prompt}")
        used_prompts.add(prompt.resolve())
        if binding["needs_owner_confirmation"]:
            pending.append(f"{name} → {filename}")

    print(f"{len(voices)} profiles read; {len(used_prompts)} distinct prompt files found")
    for mapping in pending:
        print(f"Needs Owner confirmation: {mapping}")
    print(f"{len(voices) - len(pending)} profiles eligible by identity")


if __name__ == "__main__":
    main()
