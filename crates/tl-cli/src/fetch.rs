//! Finding the model to run: a folder the user names, or one of the models tensorlens can fetch itself.
//!
//! The fetchable models are pinned: a Hugging Face repository at one revision, with the SHA-256 of every
//! file. They are downloaded once, with the system's `curl` over HTTPS, into a cache folder, and checked
//! before they are used. Nothing else in tensorlens touches the network, and `TENSORLENS_OFFLINE=1`
//! forbids this too.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

/// The model `serve` and `generate` run when none is named.
pub const DEFAULT_MODEL: &str = "pythia-70m";

struct File {
    name: &'static str,
    sha256: &'static str,
    bytes: u64,
}

/// A model tensorlens knows how to fetch.
pub struct Known {
    pub name: &'static str,
    repository: &'static str,
    revision: &'static str,
    licence: &'static str,
    files: [File; 3],
}

const TOKENIZER: File = File {
    name: "tokenizer.json",
    sha256: "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    bytes: 2_113_710,
};

/// EleutherAI's Pythia models (GPT-NeoX), as published.
pub const KNOWN: [Known; 3] = [
    Known {
        name: "pythia-70m",
        repository: "EleutherAI/pythia-70m",
        revision: "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
        licence: "Apache-2.0",
        files: [
            File {
                name: "config.json",
                sha256: "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43",
                bytes: 567,
            },
            TOKENIZER,
            File {
                name: "model.safetensors",
                sha256: "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15",
                bytes: 166_029_852,
            },
        ],
    },
    Known {
        name: "pythia-160m",
        repository: "EleutherAI/pythia-160m",
        revision: "50f5173d932e8e61f858120bcb800b97af589f46",
        licence: "Apache-2.0",
        files: [
            File {
                name: "config.json",
                sha256: "76eb275107220e450d31258f792a2efcbee109d8b62ae0088260057dec06362f",
                bytes: 569,
            },
            TOKENIZER,
            File {
                name: "model.safetensors",
                sha256: "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270",
                bytes: 374_998_696,
            },
        ],
    },
    Known {
        name: "pythia-1.4b",
        repository: "EleutherAI/pythia-1.4b",
        revision: "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
        licence: "Apache-2.0",
        files: [
            File {
                name: "config.json",
                sha256: "6ea552aa42b7437f019ccdd30b7c9b83a32dccb5170ce31b9ddbe94d00f4671c",
                bytes: 570,
            },
            TOKENIZER,
            File {
                name: "model.safetensors",
                sha256: "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c",
                bytes: 2_930_002_184,
            },
        ],
    },
];

impl Known {
    fn total(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    fn url(&self, file: &File) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repository, self.revision, file.name
        )
    }
}

/// The names of the fetchable models, for messages.
pub fn known_names() -> String {
    KNOWN
        .iter()
        .map(|known| known.name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Where fetched models are kept: `$TENSORLENS_HOME`, else `$XDG_CACHE_HOME/tensorlens`, else
/// `~/.cache/tensorlens`.
fn cache_root() -> Result<PathBuf, String> {
    let from = |name: &str| {
        std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    if let Some(home) = from("TENSORLENS_HOME") {
        return Ok(home);
    }
    if let Some(cache) = from("XDG_CACHE_HOME") {
        return Ok(cache.join("tensorlens"));
    }
    from("HOME")
        .or_else(|| from("USERPROFILE"))
        .map(|home| home.join(".cache").join("tensorlens"))
        .ok_or_else(|| "cannot find a home folder; set TENSORLENS_HOME".to_string())
}

/// The fetchable models already in the cache, verified: name and folder.
pub fn cached() -> Vec<(&'static str, PathBuf)> {
    let Ok(root) = cache_root() else {
        return Vec::new();
    };
    KNOWN
        .iter()
        .map(|known| (known, root.join("models").join(known.name)))
        .filter(|(known, folder)| is_complete(known, folder))
        .map(|(known, folder)| (known.name, folder))
        .collect()
}

/// The size of a fetchable model's weights, when `name` is one.
pub fn known_weight_bytes(name: &str) -> Option<u64> {
    KNOWN
        .iter()
        .find(|known| known.name == name)
        .map(|known| known.files.iter().map(|file| file.bytes).max().unwrap_or(0))
}

/// The folder of the model to run. `model` is a folder, the name of a fetchable model, or nothing (the
/// default model). A fetchable model that is not in the cache yet is downloaded and checked first.
pub fn resolve(model: Option<&str>) -> Result<PathBuf, String> {
    let wanted = model.unwrap_or(DEFAULT_MODEL);
    if Path::new(wanted).is_dir() {
        return Ok(PathBuf::from(wanted));
    }
    let Some(known) = KNOWN.iter().find(|known| known.name == wanted) else {
        return Err(format!(
            "{wanted:?} is neither a model folder nor a model TensorLens can fetch ({})",
            known_names()
        ));
    };
    let folder = cache_root()?.join("models").join(known.name);
    if is_complete(known, &folder) {
        return Ok(folder);
    }
    if std::env::var_os("TENSORLENS_OFFLINE").is_some_and(|value| !value.is_empty() && value != "0")
    {
        return Err(format!(
            "{} is not in {} and TENSORLENS_OFFLINE forbids downloading it",
            known.name,
            folder.display()
        ));
    }
    download(known, &folder)?;
    Ok(folder)
}

/// The marker a verified download leaves, so start-up does not hash gigabytes every time.
fn marker(folder: &Path) -> PathBuf {
    folder.join(".tensorlens-verified")
}

fn is_complete(known: &Known, folder: &Path) -> bool {
    let verified =
        std::fs::read_to_string(marker(folder)).is_ok_and(|text| text.trim() == known.revision);
    verified
        && known.files.iter().all(|file| {
            std::fs::metadata(folder.join(file.name)).is_ok_and(|meta| meta.len() == file.bytes)
        })
}

fn sha256(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("reading {}: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("reading {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn download(known: &Known, folder: &Path) -> Result<(), String> {
    eprintln!(
        "tensorlens: fetching {} ({} at revision {}, {}, {:.0} MB)",
        known.name,
        known.repository,
        &known.revision[..12],
        known.licence,
        known.total() as f64 / 1e6
    );
    eprintln!("  from https://huggingface.co/{}", known.repository);
    eprintln!("  to   {}", folder.display());
    std::fs::create_dir_all(folder)
        .map_err(|error| format!("creating {}: {error}", folder.display()))?;
    for file in &known.files {
        let target = folder.join(file.name);
        if target.is_file() && sha256(&target)? == file.sha256 {
            continue;
        }
        let partial = folder.join(format!("{}.part", file.name));
        let status = Command::new("curl")
            .args([
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--silent",
                "--show-error",
            ])
            // A progress bar for the weights, nothing for the small files.
            .args((file.bytes > 10_000_000).then_some("--progress-bar"))
            .arg("--output")
            .arg(&partial)
            .arg(known.url(file))
            .status()
            .map_err(|error| {
                format!(
                    "cannot run curl to download {} ({error}). Download the files of \
                     https://huggingface.co/{} yourself and pass the folder with --model",
                    file.name, known.repository
                )
            })?;
        if !status.success() {
            let _ = std::fs::remove_file(&partial);
            return Err(format!("downloading {} failed ({status})", known.url(file)));
        }
        let found = sha256(&partial)?;
        if found != file.sha256 {
            let _ = std::fs::remove_file(&partial);
            return Err(format!(
                "{} does not match its pinned SHA-256 (got {found}, expected {}); nothing was kept",
                file.name, file.sha256
            ));
        }
        std::fs::rename(&partial, &target)
            .map_err(|error| format!("moving {} into place: {error}", target.display()))?;
    }
    std::fs::write(marker(folder), known.revision)
        .map_err(|error| format!("writing {}: {error}", marker(folder).display()))?;
    eprintln!("  checked against the pinned SHA-256 sums");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_is_used_as_it_is() {
        let folder = std::env::temp_dir();
        assert_eq!(resolve(Some(folder.to_str().unwrap())).unwrap(), folder);
    }

    #[test]
    fn an_unknown_name_is_refused_with_the_known_ones() {
        let error = resolve(Some("no-such-model-anywhere")).unwrap_err();
        assert!(error.contains("pythia-70m"), "{error}");
    }

    #[test]
    fn the_default_is_a_known_model_and_urls_are_pinned() {
        let known = KNOWN
            .iter()
            .find(|known| known.name == DEFAULT_MODEL)
            .expect("the default model is fetchable");
        let url = known.url(&known.files[2]);
        assert!(url.starts_with("https://huggingface.co/EleutherAI/pythia-70m/resolve/a39f36b1"));
        assert!(url.ends_with("/model.safetensors"));
        for known in &KNOWN {
            for file in &known.files {
                assert_eq!(file.sha256.len(), 64);
            }
        }
    }

    #[test]
    fn a_folder_without_its_marker_is_not_complete() {
        let folder = std::env::temp_dir().join(format!("tl-fetch-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        assert!(!is_complete(&KNOWN[0], &folder));
        std::fs::write(marker(&folder), KNOWN[0].revision).unwrap();
        // The marker alone is not enough: the files must be there at their sizes.
        assert!(!is_complete(&KNOWN[0], &folder));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
