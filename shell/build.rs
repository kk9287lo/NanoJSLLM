use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=assets/nanojsllm.rc");
    println!("cargo:rerun-if-changed=assets/nanojsllm.ico");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rc_dir = manifest_dir.join("assets");
    let rc_file = rc_dir.join("nanojsllm.rc");
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    if target_env == "gnu" {
        let obj_path = out_dir.join("nanojsllm_res.o");
        let status = Command::new("windres")
            .current_dir(&rc_dir)
            .args([
                "-I",
                ".",
                "-i",
                "nanojsllm.rc",
                "-O",
                "coff",
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status();
        match status {
            Ok(s) if s.success() => {
                println!("cargo:rustc-link-arg-bin=nanojsllm-shell={}", obj_path.display());
                return;
            }
            Ok(s) => println!("cargo:warning=windres exited with status {}", s),
            Err(e) => println!("cargo:warning=windres not available: {}", e),
        }
    }

    // Fallback / MSVC path: llvm-rc or rc.exe -> .res
    let res_path = out_dir.join("nanojsllm_res.res");
    for tool in ["rc.exe", "llvm-rc.exe", "llvm-rc"] {
        let status = Command::new(tool)
            .current_dir(&rc_dir)
            .args(["/FO", res_path.to_str().unwrap(), rc_file.to_str().unwrap()])
            .status();
        if let Ok(s) = status {
            if s.success() {
                println!("cargo:rustc-link-arg-bin=nanojsllm-shell={}", res_path.display());
                return;
            }
        }
    }
}
