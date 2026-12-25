// SPDX-License-Identifier: GPL-3.0-only
//! The manifest against the release workflow's names, and against what the
//! binary says it was built for.

use std::process::Command;

/// Each `[[assets.subprocess]]` block's `key = "value"` and `key = number`
/// lines, read without a TOML parser: the blocks are flat.
fn asset_blocks(manifest: &str) -> Vec<Vec<(String, String)>> {
    let mut blocks = Vec::new();
    let mut current: Option<Vec<(String, String)>> = None;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            blocks.extend(current.take());
            if line == "[[assets.subprocess]]" {
                current = Some(Vec::new());
            }
            continue;
        }
        if let (Some(block), Some((key, value))) = (current.as_mut(), line.split_once('=')) {
            block.push((
                key.trim().to_string(),
                value.trim().trim_matches('"').to_string(),
            ));
        }
    }
    blocks.extend(current);
    blocks
}

/// Every asset is the tarball the release workflow builds for its target and
/// accelerator, `voxtral-<target>-<suffix>.tar.gz`, where the suffix is the
/// accelerator and, for CUDA, its major version. A file named anything else is
/// never attached to a release, and the indexer refuses a release missing a
/// declared asset, so the whole release would never be listed.
#[test]
fn every_asset_is_named_for_its_build() {
    let blocks = asset_blocks(include_str!("../backend.toml"));
    assert!(
        !blocks.is_empty(),
        "no [[assets.subprocess]] in backend.toml"
    );
    for block in blocks {
        let get = |key: &str| {
            block
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        let target = get("target").expect("an asset without a target");
        let accel = get("accel").expect("an asset without an accel");
        let suffix = match accel {
            "cuda" => format!(
                "cuda{}",
                get("cuda_major").expect("a CUDA asset without cuda_major")
            ),
            other => other.to_string(),
        };
        assert_eq!(
            get("file"),
            Some(format!("voxtral-{target}-{suffix}.tar.gz").as_str()),
            "the {target} {suffix} asset"
        );
    }
}

/// `--built-for` prints the accelerator this binary carries, spelled as the
/// manifest spells it, and exits. `just stage` writes it into the `build.json`
/// beside the binary, as that file's `accel`.
/// The variables a daemon sets are absent, as they are under `just stage`.
#[test]
fn the_binary_names_the_accelerator_it_was_built_for() {
    let expected = if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "rocm") {
        "rocm"
    } else if cfg!(feature = "vulkan") {
        "vulkan"
    } else if cfg!(feature = "flex") {
        "cpu"
    } else {
        "metal"
    };
    let output = Command::new(env!("CARGO_BIN_EXE_super-voice-backend-voxtral"))
        .arg("--built-for")
        .env_remove("SUPER_VOICE_BACKEND_SOCKET")
        .env_remove("SUPER_STT_BACKEND_SOCKET")
        .output()
        .expect("run the backend");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8(output.stdout).expect("UTF-8"),
        format!("{expected}\n")
    );
    // A CPU build checks weights where no GPU is free; no asset ships it.
    if expected == "cpu" {
        return;
    }
    assert!(
        asset_blocks(include_str!("../backend.toml"))
            .iter()
            .flatten()
            .any(|(key, value)| key == "accel" && value == expected),
        "no asset in backend.toml has accel = {expected:?}"
    );
}

/// Every model returns its words with the model's own confidence, so each
/// declares `reports_word_confidence`, which needs contract v5, and none still
/// declares `word_confidence`, the draft's key, which Super Voice does not
/// read.
#[test]
fn every_model_reports_word_confidence() {
    let manifest = include_str!("../backend.toml");
    let keys: Vec<(&str, &str)> = manifest
        .lines()
        .filter_map(|line| line.split_once('='))
        .map(|(key, value)| (key.trim(), value.trim()))
        .collect();
    let models = manifest
        .lines()
        .filter(|line| line.trim() == "[[models]]")
        .count();
    let reporting = keys
        .iter()
        .filter(|&&(key, value)| key == "reports_word_confidence" && value == "true")
        .count();
    assert!(models > 0, "no models in backend.toml");
    assert_eq!(reporting, models, "a model does not report word confidence");
    assert!(
        !keys.iter().any(|&(key, _)| key == "word_confidence")
            && !manifest.contains("[models.word_confidence]"),
        "backend.toml still declares `word_confidence`"
    );
}
