//! Finding the model to run: a folder the user names, or one of the models tensorlens can fetch itself.
//!
//! The fetchable models are pinned: a Hugging Face repository at one revision, with the SHA-256 of every
//! file. They are downloaded once, with the system's `curl` over HTTPS, into a cache folder, and checked
//! before they are used. Nothing else in tensorlens touches the network, and `TENSORLENS_OFFLINE=1`
//! forbids this too.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::progress::{self, Activity};

/// Files at least this big get a moving status line while they are fetched or checked; smaller ones are done
/// before it would show.
const SHOW_PROGRESS: u64 = 10_000_000;

/// The model `generate` and `inspect` run when none is named: the smallest, quick to fetch and to run.
pub const DEFAULT_MODEL: &str = "pythia-70m";

/// The model `serve` runs when none is named: big enough for the dashboard to show something worth reading
/// (it gets "The capital of France is" right), small enough for a laptop's CPU (about 6 GB of memory).
pub const SERVE_DEFAULT_MODEL: &str = "pythia-1.4b";

/// The models `serve` offers in the dashboard's list whether or not they are in the cache: GPT-2 small, the
/// model most published circuits were found in. It is fetched the first time it is chosen.
pub const SERVE_OFFERED: [&str; 1] = ["gpt2"];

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
    /// The folder of the repository the files are in, with its trailing slash; empty for its root.
    folder: &'static str,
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
        folder: "",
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
        folder: "",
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
        folder: "",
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
        folder: "",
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
        folder: "",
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
        folder: "",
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
        folder: "",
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
        folder: "",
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
        folder: "",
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

/// A sparse autoencoder TensorLens knows how to fetch, and the model it reads.
pub struct KnownDictionary {
    model: &'static str,
    known: Known,
}

macro_rules! res_jb {
    ($name:literal, $folder:literal, $config:literal, $config_bytes:literal, $weights:literal) => {
        KnownDictionary {
            model: "gpt2",
            known: Known {
                name: $name,
                repository: "jbloom/GPT2-Small-SAEs-Reformatted",
                revision: "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9",
                licence: "MIT",
                widening: 1,
                folder: $folder,
                files: &[
                    File {
                        name: "cfg.json",
                        sha256: $config,
                        bytes: $config_bytes,
                    },
                    File {
                        name: "sae_weights.safetensors",
                        sha256: $weights,
                        bytes: 151_096_640,
                    },
                ],
            },
        }
    };
}

/// Joseph Bloom's residual-stream autoencoders for GPT-2 small: 24,576 features on the stream entering
/// each of the twelve layers.
pub const DICTIONARIES: [KnownDictionary; 12] = [
    res_jb!(
        "gpt2-res-jb-0",
        "blocks.0.hook_resid_pre/",
        "e19f1315083b38ce0b31ed0004e3dc64fb3029b8999e6610f7ecfceccd489f7f",
        1274,
        "0f59f9b8baa40b8ae042b731f801b41115e3aea38bb12d9ec304fd323e32c0a5"
    ),
    res_jb!(
        "gpt2-res-jb-1",
        "blocks.1.hook_resid_pre/",
        "a1210a9004af5a03dc37bf404e2b3642daf94f9554d0682810def8c15c1ee169",
        1274,
        "f28edd189f39a566af489bf86b340e799d8297adb57bb78220ca664b60aa1830"
    ),
    res_jb!(
        "gpt2-res-jb-2",
        "blocks.2.hook_resid_pre/",
        "5162408a2c4a3230befb9aeb455cf2e614d6e9d4742efbe7f633f86b6d21c2c7",
        1274,
        "57aae3d13394d8ecfc6950fb4d40e45cabf6ebc871f3cc52845742e5d6ffb979"
    ),
    res_jb!(
        "gpt2-res-jb-3",
        "blocks.3.hook_resid_pre/",
        "b5c12ef2bf0e4ff4b4c4be28d1221deac94165b672683d14991b9dba46e0e2ee",
        1274,
        "dd8148397ada4fd6fd189668a83c3719edfc869fc6064196c8fa85c6bafd6b65"
    ),
    res_jb!(
        "gpt2-res-jb-4",
        "blocks.4.hook_resid_pre/",
        "212082867cf85ab5cac8e6ab72db0af0c217a850c48073f341948c3bb168a5ed",
        1274,
        "7f27352d2d3b4d7a619c33a02fab455101623d1a6b4925e642dfbe32e47f1e2c"
    ),
    res_jb!(
        "gpt2-res-jb-5",
        "blocks.5.hook_resid_pre/",
        "36a3f406af216257f53b99e7f58e5f12e283adef0762defd8974d9b4657d1960",
        1274,
        "e884d76a089658fbd5ce2cd25f5579c4fa0b09a361fb3ee9b2641e54aed8d126"
    ),
    res_jb!(
        "gpt2-res-jb-6",
        "blocks.6.hook_resid_pre/",
        "ac362df90ad640a8e78def8d4f595cbc7c67c049f06698ca3b5cc5a9f5adb873",
        1274,
        "3ff899406a9fb3c33aebca365d6a8065a2f48eba9cef699543fb8602abe207be"
    ),
    res_jb!(
        "gpt2-res-jb-7",
        "blocks.7.hook_resid_pre/",
        "93d39f5eefeb5c254bf45c871fddc9527619d3626eeb0bd015e5f7330945f88e",
        1274,
        "47bfb75008fdd7ebf068044c0c3a212606aaa3f5dc05f1d1a7cffe502002c0b6"
    ),
    res_jb!(
        "gpt2-res-jb-8",
        "blocks.8.hook_resid_pre/",
        "f8c690c02ea3e1a29713748dd3922404fe59310cafaab6e376b4526b5f69c12c",
        1274,
        "d46a41aa7a9e0475c135e41dde0cb3d8510528ce3140568a18a0e29d3a624d8b"
    ),
    res_jb!(
        "gpt2-res-jb-9",
        "blocks.9.hook_resid_pre/",
        "c6d4f121d8237a8fb4525d27d91b365dc5d83c9d97c727aca0bf4b975b38cce5",
        1274,
        "beee562c3fee612b76c0e79994d45b82780c2055cfa1305d2644b598d49efec7"
    ),
    res_jb!(
        "gpt2-res-jb-10",
        "blocks.10.hook_resid_pre/",
        "3432e32c397847fdd2605642d857e6e316efb7874ada708f27d36ea21819521d",
        1277,
        "8039df054735de8291683f77557913ad67cae327ea7a0f0e6a10e9bbe3ec1d0f"
    ),
    res_jb!(
        "gpt2-res-jb-11",
        "blocks.11.hook_resid_pre/",
        "56d449043307ff43f58dd1bb999e8dda53935a767a2dcbaaa4b61974b42ffe3b",
        1277,
        "1cb4a926a342336734e12452c9eba94663b9b4855494a9ebebaba7ea104f89e6"
    ),
];

pub fn known_dictionaries() -> String {
    "gpt2-res-jb-0 to gpt2-res-jb-11 (for gpt2)".to_string()
}

/// The model a fetchable dictionary reads, when `name` is one.
pub fn dictionary_model(name: &str) -> Option<&'static str> {
    DICTIONARIES
        .iter()
        .find(|entry| entry.known.name == name)
        .map(|entry| entry.model)
}

/// Make sure the dictionary `name` is under `sae/` in `model_folder`, downloading and checking it first
/// when it is not.
pub fn resolve_dictionary(name: &str, model_folder: &Path) -> Result<PathBuf, String> {
    let Some(entry) = DICTIONARIES.iter().find(|entry| entry.known.name == name) else {
        return Err(format!(
            "{name:?} is not a dictionary TensorLens can fetch ({}); to use your own, put its folder \
             under sae/ in the model's folder",
            known_dictionaries()
        ));
    };
    let folder = model_folder.join("sae").join(name);
    if is_complete(&entry.known, &folder) {
        return Ok(folder);
    }
    if offline() {
        return Err(format!(
            "{name} is not in {} and TENSORLENS_OFFLINE forbids downloading it",
            folder.display()
        ));
    }
    download(&entry.known, &folder)?;
    Ok(folder)
}

pub fn offline() -> bool {
    std::env::var_os("TENSORLENS_OFFLINE").is_some_and(|value| !value.is_empty() && value != "0")
}

impl Known {
    fn total(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    fn url(&self, file: &File) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}{}",
            self.repository, self.revision, self.folder, file.name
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
    if offline() {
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
fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().trim_end_matches(".part").to_string())
        .unwrap_or_else(|| path.display().to_string())
}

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

/// The SHA-256 of a file, with a moving line while a big one is read: checking 3 GB takes a while.
fn sha256(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|error| format!("reading {}: {error}", path.display()))?;
    let total = file.metadata().map(|meta| meta.len()).unwrap_or(0);
    let read_so_far = Arc::new(AtomicU64::new(0));
    let _activity = (total >= SHOW_PROGRESS).then(|| {
        let name = file_name(path);
        let read_so_far = Arc::clone(&read_so_far);
        Activity::start(move |elapsed| {
            format!(
                "checking {name}  {}",
                progress::transfer(read_so_far.load(Ordering::Relaxed), total, elapsed)
            )
        })
    });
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
        read_so_far.fetch_add(read as u64, Ordering::Relaxed);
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
        let child = Command::new("curl")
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
            .arg("--output")
            .arg(&partial)
            .arg(known.url(file))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            // curl's own error comes back in ours, rather than through the middle of the moving line.
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| {
                format!(
                    "cannot run curl to download {} ({error}). Download the files of \
                     https://huggingface.co/{} yourself and pass the folder with --model",
                    file.name, known.repository
                )
            })?;
        // How far it is comes from the size of the file curl is writing.
        let activity = (file.bytes >= SHOW_PROGRESS).then(|| {
            let (name, total, watched) = (file.name, file.bytes, partial.clone());
            Activity::start(move |elapsed| {
                let done = std::fs::metadata(&watched)
                    .map(|meta| meta.len())
                    .unwrap_or(0);
                if done == 0 {
                    format!(
                        "fetching {name}  connecting to huggingface.co, {}",
                        progress::duration(elapsed.as_secs_f64())
                    )
                } else {
                    format!(
                        "fetching {name}  {}",
                        progress::transfer(done, total, elapsed)
                    )
                }
            })
        });
        let output = child
            .wait_with_output()
            .map_err(|error| format!("waiting for curl: {error}"))?;
        drop(activity);
        if !output.status.success() {
            let _ = std::fs::remove_file(&partial);
            let said = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "downloading {} failed ({}){}",
                known.url(file),
                output.status,
                if said.trim().is_empty() {
                    String::new()
                } else {
                    format!(": {}", said.trim())
                }
            ));
        }
        if file.bytes >= SHOW_PROGRESS {
            eprintln!("  fetched {} ({})", file.name, progress::size(file.bytes));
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
    fn the_serve_default_is_a_known_model() {
        assert!(KNOWN.iter().any(|known| known.name == SERVE_DEFAULT_MODEL));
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
