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
    /// How many bytes of memory a stored weight byte takes once loaded: 2 for f16 weights (held as f32), 1
    /// for f32 ones.
    widening: u64,
    files: &'static [File],
}

const TOKENIZER: File = File {
    name: "tokenizer.json",
    sha256: "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    bytes: 2_113_710,
};

/// EleutherAI's Pythia models (GPT-NeoX) and OpenAI's GPT-2 small, as published.
pub const KNOWN: [Known; 9] = [
    Known {
        name: "pythia-70m",
        repository: "EleutherAI/pythia-70m",
        revision: "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
        licence: "Apache-2.0",
        widening: 2,
        files: &[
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
        widening: 2,
        files: &[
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
        name: "pythia-410m",
        repository: "EleutherAI/pythia-410m",
        revision: "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
        licence: "Apache-2.0",
        widening: 2,
        files: &[
            File {
                name: "config.json",
                sha256: "d4c11e84a59c8af4d88446bba53b718f7aef740daa070ded08fd6a9a3aca4fc6",
                bytes: 570,
            },
            TOKENIZER,
            File {
                name: "model.safetensors",
                sha256: "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
                bytes: 911_373_632,
            },
        ],
    },
    Known {
        name: "pythia-1b",
        repository: "EleutherAI/pythia-1b",
        revision: "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
        licence: "Apache-2.0",
        widening: 2,
        files: &[
            File {
                name: "config.json",
                sha256: "302d6702a29de1039066e41404877fb8c53b7ddc82e88f9aba277f230086cfe0",
                bytes: 569,
            },
            TOKENIZER,
            File {
                name: "model.safetensors",
                sha256: "7e6dff44849e036a73296368e663bd9420009977f03a8d4d747b234264f37107",
                bytes: 2_090_701_528,
            },
        ],
    },
    Known {
        name: "pythia-1.4b",
        repository: "EleutherAI/pythia-1.4b",
        revision: "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
        licence: "Apache-2.0",
        widening: 2,
        files: &[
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
    Known {
        name: "pythia-2.8b",
        repository: "EleutherAI/pythia-2.8b",
        revision: "2a259cdd96a4beb1cdf467512e3904197345f6a9",
        licence: "Apache-2.0",
        widening: 2,
        files: &[
            File {
                name: "config.json",
                sha256: "fe1a9b9550935517588c98f89df24db7d7eadf4c4a00dd32e127a2d4585e9827",
                bytes: 571,
            },
            TOKENIZER,
            File {
                name: "model.safetensors",
                sha256: "ab496f1c3fd79e3c749a9d5414136a2c8e4224f94eecb261970315cdb0f813fe",
                bytes: 5_684_693_096,
            },
        ],
    },
    Known {
        name: "pythia-6.9b",
        repository: "EleutherAI/pythia-6.9b",
        revision: "c0e3eee36dc47af0c49f361c74cfe459c09f7f23",
        licence: "Apache-2.0",
        widening: 2,
        files: &[
            File {
                name: "config.json",
                sha256: "d7f2d0bbfa279e3324423a2882d8fd1e1276fce7806a152cf5f5648733fdccab",
                bytes: 571,
            },
            File {
                name: "model.safetensors.index.json",
                sha256: "d89b85688f4f2cffd1963313c11e4cec758f7fe6b27fdbbf3ee4180d5b48d063",
                bytes: 43_975,
            },
            TOKENIZER,
            File {
                name: "model-00001-of-00002.safetensors",
                sha256: "34782c3cf3cd80d1eae11d42f1b23c024226651da9c3f2ad61e35afbd724f62b",
                bytes: 9_911_600_880,
            },
            File {
                name: "model-00002-of-00002.safetensors",
                sha256: "f73019e3a2ce46f8a57f3a35509900df3bb21051da3d28408c646487e6c4451c",
                bytes: 3_937_278_816,
            },
        ],
    },
    Known {
        name: "pythia-12b",
        repository: "EleutherAI/pythia-12b",
        revision: "bb1e3e710cdf6b524461d543cfb5ba773f0a81b6",
        licence: "Apache-2.0",
        widening: 2,
        files: &[
            File {
                name: "config.json",
                sha256: "0209f3579c4f3fadb715aa63d6e40f4a2dd17ee0369aea7833298582bfc97e3c",
                bytes: 571,
            },
            File {
                name: "model.safetensors.index.json",
                sha256: "a3beb3f558edfc64ab06bb02adacca8ca01f211c7a0dad6974c04bca2fe77376",
                bytes: 49_443,
            },
            TOKENIZER,
            File {
                name: "model-00001-of-00003.safetensors",
                sha256: "962f068c6b1c898d6bafec43a394ea64f0d5fc5f8215da651606955d418dfbff",
                bytes: 9_811_441_814,
            },
            File {
                name: "model-00002-of-00003.safetensors",
                sha256: "1af79279e8946de577ae27d7d71136e9dde72581048023b5073014e91ef9e810",
                bytes: 9_925_840_824,
            },
            File {
                name: "model-00003-of-00003.safetensors",
                sha256: "78e64bf62882c9fa1d853a30f47bdff919012a27e433a80ffd25606a1a784d51",
                bytes: 4_105_922_122,
            },
        ],
    },
    Known {
        name: "gpt2",
        repository: "openai-community/gpt2",
        revision: "607a30d783dfa663caf39e06633721c8d4cfcd7e",
        licence: "MIT",
        widening: 1,
        files: &[
            File {
                name: "config.json",
                sha256: "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
                bytes: 665,
            },
            File {
                name: "tokenizer.json",
                sha256: "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
                bytes: 1_355_256,
            },
            File {
                name: "model.safetensors",
                sha256: "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
                bytes: 548_105_171,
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

/// The memory a fetchable model's weights take once loaded, when `name` is one.
pub fn known_loaded_bytes(name: &str) -> Option<u64> {
    KNOWN.iter().find(|known| known.name == name).map(|known| {
        known
            .files
            .iter()
            .filter(|file| file.name.ends_with(".safetensors"))
            .map(|file| file.bytes)
            .sum::<u64>()
            * known.widening
    })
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
    for file in known.files {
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
            for file in known.files {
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
