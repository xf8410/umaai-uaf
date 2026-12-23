//! 测试支撑（仓根与数据目录定位）

use std::path::{Path, PathBuf};

/// 仓根目录（任一成员 crate 的 `CARGO_MANIFEST_DIR` 上溯两级）
pub fn repo_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .expect("crate 目录上溯两级即仓根（成员都在 crates/ 下一层）")
}

/// 统一数据目录（`<仓根>/data`）
pub fn data_dir() -> PathBuf {
    repo_root().join("data")
}

/// 引擎静态数据根：优先取 `<仓根>/data`，未补齐时回退到子模块 `umaai_next/gamedata`
pub fn static_data_dir() -> Option<PathBuf> {
    let data = data_dir();
    if data.join("constants.json").exists() {
        return Some(data);
    }
    let submodule = repo_root().join("umaai_next").join("gamedata");
    submodule
        .join("constants.json")
        .exists()
        .then_some(submodule)
}
