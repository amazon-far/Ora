"""Install selected Ora policy and drafter repositories at their pinned Hub revisions."""

# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface-hub==0.36.2"]
# ///

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import re
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

RELEASE = {
    "policy": ("Amazon-FAR/Ora-BF16", "88b958391af7f29bcbbd166727d104d45391b713"),
    "policy-fp8": ("Amazon-FAR/Ora-FP8", "cc37182a6e944782cbc5cf7ae8285c9306c48510"),
    "policy-nvfp4": ("Amazon-FAR/Ora-NVFP4", "286a55dbcae7775a80776ef08ce7a84081395edd"),
    "dflash2": ("Amazon-FAR/Ora-DFlash2-BF16", "edc254f2a90b2c44d5eaeb570988ac6c915742d4"),
    "dflash2-fp8": ("Amazon-FAR/Ora-DFlash2-FP8", "4e2430f0e1cb7e2cde70dada7a749023e69d41f2"),
    "dflash2-nvfp4": ("Amazon-FAR/Ora-DFlash2-NVFP4", "a62efd211a0775dde9ebd1b9afea0833fe42c506"),
}
LEGACY_TEMPLATE = "one_model/models/qwen3_5/chat_templates/qwen3_5.jinja"
POLICY_FILES = (
    "action_config.json",
    "action_tokenizer.pt",
    "action_tokenizer_stats.json",
    "norm_stats.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
DEFAULT_COMPONENTS = ("policy-fp8", "dflash2-fp8")


def install(models: Path, repo: str | None = None, revision: str | None = None, components=None) -> None:
    pins = RELEASE
    legacy = repo is not None or revision is not None
    if legacy:
        if not repo or not revision:
            raise ValueError("Supply both --repo and --revision to use a combined-layout repository.")
        pins = {name: (repo, revision) for name in RELEASE}
    if components is None:
        components = ("policy", "dflash2") if legacy else DEFAULT_COMPONENTS
    components = tuple(dict.fromkeys(components))
    if any(not re.fullmatch(r"[a-f0-9]{40}", pins[name][1]) for name in components):
        raise ValueError("Use a full Hugging Face commit SHA for the revision.")
    models = models.resolve()
    views = models / ".snapshots"
    views.mkdir(parents=True, exist_ok=True)
    manifest = "".join(f"{name} {repo_id}@{sha}\n" for name, (repo_id, sha) in pins.items())
    release = views / hashlib.sha256(manifest.encode()).hexdigest()
    with tempfile.TemporaryDirectory(dir=views) as temporary:
        staged = Path(temporary)
        for name in components:
            repo_id, sha = pins[name]
            if (release / name).is_dir():
                continue
            policy = name.startswith("policy")
            files = ["config.json", "model.safetensors"]
            if policy:
                files.extend(
                    (*POLICY_FILES, "one_model_config.json" if legacy else "ora_config.json", "chat_template.jinja")
                )
                if name == "policy-nvfp4":
                    files.append("hf_quant_config.json")
            else:
                files.append("draft_vocab.safetensors")
            prefix = ""
            if legacy:
                source = "policy-nvfp4" if name == "policy-nvfp4" else "policy-bf16" if policy else "dflash2-bf16"
                prefix = f"{source}/"
            patterns = [prefix + file for file in files]
            if legacy and policy:
                patterns.append(LEGACY_TEMPLATE)
            snapshot = Path(
                snapshot_download(repo_id, revision=sha, cache_dir=models / ".hub", allow_patterns=patterns)
            )
            directory = staged / name
            directory.mkdir()
            for file in files:
                asset = snapshot / (prefix + file)
                if legacy and file == "chat_template.jinja" and not asset.exists():
                    asset = snapshot / LEGACY_TEMPLATE
                if not asset.is_file() or asset.stat().st_size == 0:
                    raise FileNotFoundError(asset)
                (directory / file).hardlink_to(asset.resolve(strict=True))

        with (models / ".install.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            for name in components:
                alias = models / name
                if os.path.lexists(alias) and (not alias.is_symlink() or alias.readlink() != Path(".current", name)):
                    raise FileExistsError(f"{alias} already exists. Select a separate MODELS_DIR for Hub snapshots.")
            release.mkdir(exist_ok=True)
            for name in components:
                if not (release / name).exists():
                    (staged / name).rename(release / name)
                if not (models / name).is_symlink():
                    (models / name).symlink_to(Path(".current", name))
            marker = staged / "revision.txt"
            marker.write_text(manifest)
            marker.replace(release / marker.name)
            current = staged / "current"
            current.symlink_to(release.relative_to(models))
            current.replace(models / ".current")
            for name in RELEASE:
                alias = models / name
                if not (release / name).is_dir() and alias.is_symlink() and alias.readlink() == Path(".current", name):
                    alias.unlink()
    print(f"Installed {', '.join(components)} in {models}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--repo", help="Use a combined-layout repository at the commit supplied with --revision")
    parser.add_argument("--revision", help="Full commit SHA of the combined-layout repository")
    parser.add_argument("--components", nargs="+", choices=RELEASE)
    args = parser.parse_args()
    install(args.models_dir, args.repo, args.revision, args.components)
