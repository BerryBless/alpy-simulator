//! Local 3D Asset Catalog Browser & On-Demand Blender `.blend` -> `.glb` Cached Converter.
//!
//! Public MIT Repository Cleanliness Guarantee:
//! - The tracked template `catalog_sources.json` ships completely empty (`sources: []`).
//! - User-configured local catalog roots are stored ONLY in the gitignored
//!   `catalog_sources.local.json` file (and converted `.blend` caches under `Sessions/CatalogCache/`).
//! - Supports both rich unified index manifests (`_unified/unified_catalog.json` or
//!   `unified_catalog.json`) and plain recursive folder scanning (`.glb`, `.gltf`, `.vrm`,
//!   `.fbx`, `.obj`, `.pmx`, `.blend`).

use crate::cycles_bridge::find_blender_executable;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, UNIX_EPOCH};

pub const TRACKED_EMPTY_CATALOG_FILE: &str = "catalog_sources.json";
pub const LOCAL_CATALOG_CONFIG_FILE: &str = "catalog_sources.local.json";
const BLEND_CONVERT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_GENERIC_SCAN_FILES: usize = 2_000;
const MAX_GENERIC_SCAN_DEPTH: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CatalogSourceEntry {
    pub label: String,
    pub root_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CatalogConfig {
    #[serde(default = "default_catalog_version")]
    pub version: u32,
    #[serde(default)]
    pub sources: Vec<CatalogSourceEntry>,
}

fn default_catalog_version() -> u32 {
    1
}

impl Default for CatalogConfig {
    fn default() -> Self {
        Self {
            version: 1,
            sources: Vec::new(),
        }
    }
}

impl CatalogConfig {
    /// Resolves the workspace directory containing `catalog_sources.local.json` / `catalog_sources.json`.
    pub fn config_base_dir() -> PathBuf {
        if let Ok(cwd) = std::env::current_dir() {
            if cwd.join(LOCAL_CATALOG_CONFIG_FILE).is_file()
                || cwd.join(TRACKED_EMPTY_CATALOG_FILE).is_file()
            {
                return cwd;
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            for anc in exe.ancestors().skip(1).take(4) {
                if anc.join(LOCAL_CATALOG_CONFIG_FILE).is_file()
                    || anc.join(TRACKED_EMPTY_CATALOG_FILE).is_file()
                {
                    return anc.to_path_buf();
                }
            }
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    pub fn local_config_path() -> PathBuf {
        Self::config_base_dir().join(LOCAL_CATALOG_CONFIG_FILE)
    }

    /// Loads `catalog_sources.local.json` if present; otherwise falls back to `catalog_sources.json`
    /// (which is empty in public GitHub clones).
    pub fn load_default() -> Self {
        let base = Self::config_base_dir();
        let local_p = base.join(LOCAL_CATALOG_CONFIG_FILE);
        if local_p.is_file()
            && let Ok(cfg) = Self::load_from(&local_p)
        {
            return cfg;
        }
        let tracked_p = base.join(TRACKED_EMPTY_CATALOG_FILE);
        if tracked_p.is_file()
            && let Ok(cfg) = Self::load_from(&tracked_p)
        {
            return cfg;
        }
        Self::default()
    }

    pub fn load_from(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("read catalog config: {e}"))?;
        serde_json::from_str::<Self>(&raw).map_err(|e| format!("parse catalog config: {e}"))
    }

    /// Atomically persists user catalog sources to `path` (always `catalog_sources.local.json` in GUI).
    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent).map_err(|e| format!("create config dir: {e}"))?;
        let pretty =
            serde_json::to_string_pretty(self).map_err(|e| format!("serialize catalog config: {e}"))?;
        let mut tmp =
            tempfile::NamedTempFile::new_in(parent).map_err(|e| format!("temp config file: {e}"))?;
        tmp.write_all(pretty.as_bytes())
            .map_err(|e| format!("write temp config: {e}"))?;
        tmp.as_file()
            .sync_all()
            .map_err(|e| format!("sync temp config: {e}"))?;
        tmp.persist(path)
            .map_err(|e| format!("persist catalog config: {}", e.error))?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    Glb,
    Gltf,
    Vrm,
    Fbx,
    Obj,
    Pmx,
    Blend,
}

impl ModelFormat {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "glb" => Some(Self::Glb),
            "gltf" => Some(Self::Gltf),
            "vrm" => Some(Self::Vrm),
            "fbx" => Some(Self::Fbx),
            "obj" => Some(Self::Obj),
            "pmx" => Some(Self::Pmx),
            "blend" => Some(Self::Blend),
            _ => None,
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            Self::Glb => "GLB",
            Self::Gltf => "GLTF",
            Self::Vrm => "VRM",
            Self::Fbx => "FBX",
            Self::Obj => "OBJ",
            Self::Pmx => "PMX",
            Self::Blend => "BLEND",
        }
    }

    /// Priority rank when an item has multiple 3D formats (lower = preferred direct native load).
    fn priority_rank(self) -> u8 {
        match self {
            Self::Vrm => 0,
            Self::Glb => 1,
            Self::Gltf => 2,
            Self::Fbx => 3,
            Self::Pmx => 4,
            Self::Obj => 5,
            Self::Blend => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogPresetGroup {
    Endfield,
    SilverPalace,
}

#[derive(Debug, Clone)]
pub struct CatalogItem {
    pub id: String,
    pub name: String,
    pub source_label: String,
    pub category: String,
    pub summary: String,
    pub model_path: PathBuf,
    pub format: ModelFormat,
    pub thumb_path: Option<PathBuf>,
    pub search_blob: String,
}

impl CatalogItem {
    /// Classifies playable Endfield / Silver Palace hero characters from connected catalog metadata
    /// while excluding weapons, monsters, VFX, environments, and duplicate NPC FBX exports.
    pub fn preset_group(&self) -> Option<CatalogPresetGroup> {
        let id_low = self.id.to_ascii_lowercase();
        let src_low = self.source_label.to_ascii_lowercase();
        let cat_low = self.category.to_ascii_lowercase();

        if id_low.starts_with("ef_char_") || id_low == "laevatain_merged" {
            return Some(CatalogPresetGroup::Endfield);
        }
        if id_low.starts_with("sp_hero_") {
            return Some(CatalogPresetGroup::SilverPalace);
        }

        let is_non_char = cat_low.contains("무기")
            || cat_low.contains("weapon")
            || cat_low.contains("몬스터")
            || cat_low.contains("이펙트")
            || cat_low.contains("effect")
            || cat_low.contains("배경")
            || cat_low.contains("던전")
            || cat_low.contains("environment")
            || cat_low.contains("소품")
            || cat_low.contains("탈것")
            || cat_low.contains("보스")
            || cat_low.contains("비히어로")
            || id_low.starts_with("endfield_fbx_");
        if is_non_char {
            return None;
        }

        if (src_low.contains("엔드필드") || src_low.contains("endfield"))
            && (cat_low.contains("플레이어블") || cat_low.contains("playable"))
        {
            return Some(CatalogPresetGroup::Endfield);
        }
        if (src_low.contains("실버 팰리스")
            || src_low.contains("실버팰리스")
            || src_low.contains("silver palace")
            || src_low.contains("silver_palace"))
            && (cat_low.contains("히어로 캐릭터") || cat_low.contains("hero character"))
        {
            return Some(CatalogPresetGroup::SilverPalace);
        }
        None
    }

    /// Compact button label for the preset grid (full name & ID remain on hover tooltip).
    pub fn short_preset_label(&self) -> String {
        let primary = self
            .name
            .split(" / ")
            .next()
            .unwrap_or(&self.name)
            .trim();
        primary
            .strip_suffix(" (Default)")
            .unwrap_or(primary)
            .trim()
            .to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionSourceKind {
    SilverPalacePsa,
    EndfieldBin,
    CatalogOther,
}

#[derive(Debug, Clone)]
pub struct MotionFolderGroup {
    pub label: String,
    pub kind: MotionSourceKind,
    pub dir_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct CatalogMotionClip {
    pub name: String,
    pub rel_category: String,
    pub format_badge: &'static str,
    pub path: PathBuf,
    pub search_blob: String,
}

#[derive(Debug, Clone, Default)]
pub struct CatalogMotionIndex {
    pub groups: Vec<MotionFolderGroup>,
    pub other_clips: Vec<CatalogMotionClip>,
}

impl CatalogMotionIndex {
    /// Fast (< 10 ms) startup discovery of motion folder groups (Silver Palace PSA hero/category dirs,
    /// Endfield decoded `.bin` char/common dirs) and direct 3D motion files (`.bvh`/`.anim`/animated `.glb`/`.fbx`).
    /// Never hardcodes any local path; derives everything strictly from `CatalogConfig`.
    pub fn discover_from_config(config: &CatalogConfig) -> Self {
        let mut groups = Vec::new();
        let mut other_clips = Vec::new();
        let mut seen_groups: HashSet<String> = HashSet::new();
        let mut seen_clips: HashSet<String> = HashSet::new();

        for src in &config.sources {
            let root = PathBuf::from(src.root_path.trim());
            if !root.is_dir() {
                continue;
            }

            // 1. Silver Palace ActorX .psa folders (`.../silver_palace/animations/psa/SilverPalace/Content/ArtRes/AnimRes`)
            let sp_anim_res = root
                .join("silver_palace")
                .join("animations")
                .join("psa")
                .join("SilverPalace")
                .join("Content")
                .join("ArtRes")
                .join("AnimRes");
            if sp_anim_res.is_dir() {
                let hero_dir = sp_anim_res.join("Hero");
                if hero_dir.is_dir()
                    && let Ok(rd) = std::fs::read_dir(&hero_dir)
                {
                    let mut heroes: Vec<(String, PathBuf)> = rd
                        .flatten()
                        .filter_map(|e| {
                            let p = e.path();
                            if p.is_dir() {
                                Some((e.file_name().to_string_lossy().to_string(), p))
                            } else {
                                None
                            }
                        })
                        .collect();
                    heroes.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
                    for (hname, hp) in heroes {
                        let key = hp.to_string_lossy().to_ascii_lowercase();
                        if seen_groups.insert(key) {
                            groups.push(MotionFolderGroup {
                                label: format!("히어로 · {hname}"),
                                kind: MotionSourceKind::SilverPalacePsa,
                                dir_path: hp,
                            });
                        }
                    }
                }
                if let Ok(rd) = std::fs::read_dir(&sp_anim_res) {
                    let mut others: Vec<(String, PathBuf)> = rd
                        .flatten()
                        .filter_map(|e| {
                            let p = e.path();
                            let nm = e.file_name().to_string_lossy().to_string();
                            if p.is_dir() && !nm.eq_ignore_ascii_case("Hero") {
                                Some((nm, p))
                            } else {
                                None
                            }
                        })
                        .collect();
                    others.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
                    for (cname, cp) in others {
                        let key = cp.to_string_lossy().to_ascii_lowercase();
                        if seen_groups.insert(key) {
                            groups.push(MotionFolderGroup {
                                label: format!("분류 · {cname}"),
                                kind: MotionSourceKind::SilverPalacePsa,
                                dir_path: cp,
                            });
                        }
                    }
                }
            }

            // 2. Endfield decoded ACL `.bin` folders (`.../endfield/animations/decoded_bin/<group>`)
            let ef_decoded = root
                .join("endfield")
                .join("animations")
                .join("decoded_bin");
            if ef_decoded.is_dir()
                && let Ok(rd) = std::fs::read_dir(&ef_decoded)
            {
                let mut ef_dirs: Vec<(String, PathBuf)> = rd
                    .flatten()
                    .filter_map(|e| {
                        let p = e.path();
                        if p.is_dir() {
                            Some((e.file_name().to_string_lossy().to_string(), p))
                        } else {
                            None
                        }
                    })
                    .collect();
                ef_dirs.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
                for (dname, dp) in ef_dirs {
                    let key = dp.to_string_lossy().to_ascii_lowercase();
                    if seen_groups.insert(key) {
                        groups.push(MotionFolderGroup {
                            label: dname,
                            kind: MotionSourceKind::EndfieldBin,
                            dir_path: dp,
                        });
                    }
                }
            }

            // 3. Direct 3D motion files from unified_catalog.json (`.bvh`, `.anim`, motion `.glb`/`.fbx`)
            let unified_a = root.join("_unified").join("unified_catalog.json");
            let unified_b = root.join("unified_catalog.json");
            let manifest_path = if unified_a.is_file() {
                Some(unified_a)
            } else if unified_b.is_file() {
                Some(unified_b)
            } else {
                None
            };
            if let Some(mpath) = manifest_path
                && let Ok(raw) = std::fs::read_to_string(&mpath)
                && let Ok(val) = serde_json::from_str::<Value>(&raw)
                && let Some(arr) = val
                    .get("items")
                    .and_then(|v| v.as_array())
                    .or_else(|| val.as_array())
            {
                for item in arr {
                    let Some(obj) = item.as_object() else {
                        continue;
                    };
                    let cat = obj
                        .get("category")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let src_lbl = obj
                        .get("source_label")
                        .and_then(|v| v.as_str())
                        .unwrap_or(&src.label);
                    let item_name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let cat_low = cat.to_ascii_lowercase();
                    let name_low = item_name.to_ascii_lowercase();
                    let is_motion_entry = cat_low.contains("모션")
                        || cat_low.contains("애니메이션")
                        || cat_low.contains("motion")
                        || cat_low.contains("anim")
                        || name_low.contains("모션")
                        || name_low.contains("춤")
                        || name_low.contains("dance")
                        || name_low.contains("mocap");

                    let mut cands: Vec<&str> = Vec::new();
                    if let Some(f3d) = obj.get("files_3d").and_then(|v| v.as_array()) {
                        for f in f3d {
                            if let Some(s) = f.as_str() {
                                cands.push(s);
                            }
                        }
                    }
                    if let Some(s) = obj.get("external_path").and_then(|v| v.as_str()) {
                        cands.push(s);
                    }
                    if let Some(links) = obj.get("extra_links").and_then(|v| v.as_array()) {
                        for lk in links {
                            if let Some(s) = lk.get("href").and_then(|v| v.as_str()) {
                                cands.push(s);
                            }
                        }
                    }

                    for c in cands {
                        let Some(full) = resolve_manifest_path(&root, c) else {
                            continue;
                        };
                        let Some(ext) = full
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.to_ascii_lowercase())
                        else {
                            continue;
                        };
                        let badge = match ext.as_str() {
                            "bvh" => "BVH",
                            "anim" => "ANIM",
                            "psa" => "PSA",
                            "glb" if is_motion_entry => "GLB",
                            "gltf" if is_motion_entry => "GLTF",
                            "fbx" if is_motion_entry => "FBX",
                            _ => continue,
                        };
                        if !full.is_file() {
                            continue;
                        }
                        let dkey = full.to_string_lossy().to_ascii_lowercase();
                        if !seen_clips.insert(dkey) {
                            continue;
                        }
                        let stem = full
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or(item_name)
                            .to_string();
                        let display = if item_name.is_empty() || item_name.eq_ignore_ascii_case(&stem) {
                            stem.clone()
                        } else {
                            format!("{stem} ({item_name})")
                        };
                        let search_blob =
                            format!("{display} {src_lbl} {cat} {badge}").to_ascii_lowercase();
                        other_clips.push(CatalogMotionClip {
                            name: display,
                            rel_category: src_lbl.to_string(),
                            format_badge: badge,
                            path: full,
                            search_blob,
                        });
                    }
                }
            } else {
                // Plain folder fallback: scan up to depth 3 for `.bvh`, `.anim`, `.psa`, `.bin`
                let mut stack = vec![(root.clone(), 0usize)];
                let mut scanned = 0usize;
                while let Some((dir, depth)) = stack.pop() {
                    if scanned >= 2000 {
                        break;
                    }
                    let Ok(rd) = std::fs::read_dir(&dir) else {
                        continue;
                    };
                    for ent in rd.flatten() {
                        if scanned >= 2000 {
                            break;
                        }
                        let p = ent.path();
                        let Ok(ft) = ent.file_type() else {
                            continue;
                        };
                        if ft.is_symlink() {
                            continue;
                        }
                        if ft.is_dir() && depth < 3 {
                            stack.push((p, depth + 1));
                            continue;
                        }
                        if !ft.is_file() {
                            continue;
                        }
                        let Some(ext) = p
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.to_ascii_lowercase())
                        else {
                            continue;
                        };
                        let badge = match ext.as_str() {
                            "bvh" => "BVH",
                            "anim" => "ANIM",
                            "psa" => "PSA",
                            "bin" => "BIN",
                            _ => continue,
                        };
                        let dkey = p.to_string_lossy().to_ascii_lowercase();
                        if !seen_clips.insert(dkey) {
                            continue;
                        }
                        scanned += 1;
                        let name = p
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Motion")
                            .to_string();
                        let search_blob =
                            format!("{name} {} {badge}", src.label).to_ascii_lowercase();
                        other_clips.push(CatalogMotionClip {
                            name,
                            rel_category: src.label.clone(),
                            format_badge: badge,
                            path: p,
                            search_blob,
                        });
                    }
                }
            }
        }

        other_clips.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
        Self {
            groups,
            other_clips,
        }
    }

    pub fn group_indices(&self, kind: MotionSourceKind) -> Vec<usize> {
        self.groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.kind == kind)
            .map(|(i, _)| i)
            .collect()
    }

    /// Lazily scans all motion clips inside a selected folder group (capped at 8,000 files).
    pub fn scan_group_clips(group: &MotionFolderGroup) -> Vec<CatalogMotionClip> {
        let (target_ext, badge) = match group.kind {
            MotionSourceKind::SilverPalacePsa => ("psa", "PSA"),
            MotionSourceKind::EndfieldBin => ("bin", "BIN"),
            MotionSourceKind::CatalogOther => return Vec::new(),
        };
        let mut out = Vec::new();
        let mut stack = vec![group.dir_path.clone()];
        while let Some(dir) = stack.pop() {
            if out.len() >= 8_000 {
                break;
            }
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for ent in rd.flatten() {
                if out.len() >= 8_000 {
                    break;
                }
                let p = ent.path();
                let Ok(ft) = ent.file_type() else {
                    continue;
                };
                if ft.is_symlink() {
                    continue;
                }
                if ft.is_dir() {
                    stack.push(p);
                    continue;
                }
                if !ft.is_file() {
                    continue;
                }
                if !p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case(target_ext))
                {
                    continue;
                }
                let name = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("clip")
                    .to_string();
                let rel_category = p
                    .parent()
                    .and_then(|pp| pp.strip_prefix(&group.dir_path).ok())
                    .map(|r| r.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_default();
                let search_blob =
                    format!("{name} {rel_category} {} {badge}", group.label).to_ascii_lowercase();
                out.push(CatalogMotionClip {
                    name,
                    rel_category,
                    format_badge: badge,
                    path: p,
                    search_blob,
                });
            }
        }
        out.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
        out
    }

    /// Finds the best matching motion folder group for the currently loaded character (`actor_id` / `actor_name`).
    pub fn find_matching_group_for_actor(&self, actor_id: &str, actor_name: &str) -> Option<usize> {
        let hay = format!("{actor_id} {actor_name}").to_ascii_lowercase();
        // 1. Direct Endfield chr_XXXX token match (e.g. `chr_0002_endminm`, `chr_0011`)
        for (i, g) in self.groups.iter().enumerate() {
            if g.kind == MotionSourceKind::EndfieldBin {
                let gl = g.label.to_ascii_lowercase();
                if gl.starts_with("chr_") && hay.contains(&gl) {
                    return Some(i);
                }
            }
        }
        // 2. Direct Silver Palace Hero name match (e.g. `Faessy`, `Alf`, `Ashley`)
        for (i, g) in self.groups.iter().enumerate() {
            if g.kind == MotionSourceKind::SilverPalacePsa
                && let Some(hname) = g.label.strip_prefix("히어로 · ")
            {
                let hl = hname.to_ascii_lowercase();
                if hl.len() >= 3 && hay.contains(&hl) {
                    return Some(i);
                }
            }
        }
        // 3. Fallback Endfield common rig (`_common_girl` / `_common_lady`) for Endfield characters without dedicated folder
        if hay.contains("endfield") || hay.contains("chr_00") || hay.contains("xaihi") || hay.contains("laevat") {
            if let Some(i) = self
                .groups
                .iter()
                .position(|g| g.kind == MotionSourceKind::EndfieldBin && g.label == "_common_girl")
            {
                return Some(i);
            }
        }
        None
    }
}

#[derive(Debug, Clone, Default)]
pub struct CatalogIndex {
    pub config: CatalogConfig,
    pub items: Vec<CatalogItem>,
    pub source_labels: Vec<String>,
    pub last_status: String,
}

impl CatalogIndex {
    /// Returns indices of all playable Endfield character presets sorted by short label.
    pub fn preset_indices(&self, group: CatalogPresetGroup) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, it)| it.preset_group() == Some(group))
            .map(|(i, _)| i)
            .collect();
        out.sort_by(|&a, &b| {
            self.items[a]
                .short_preset_label()
                .to_ascii_lowercase()
                .cmp(&self.items[b].short_preset_label().to_ascii_lowercase())
                .then_with(|| self.items[a].id.cmp(&self.items[b].id))
        });
        out
    }

    /// Pre-converts all `.blend` Endfield & Silver Palace catalog presets into `Sessions/CatalogCache/`
    /// in parallel so clicking any preset in the GUI loads instantaneously with zero wait.
    pub fn precache_character_presets(&self, workers: usize) -> (usize, usize, usize) {
        let mut targets: Vec<&CatalogItem> = self
            .preset_indices(CatalogPresetGroup::Endfield)
            .into_iter()
            .chain(self.preset_indices(CatalogPresetGroup::SilverPalace))
            .map(|i| &self.items[i])
            .filter(|it| it.format == ModelFormat::Blend)
            .collect();
        targets.dedup_by(|a, b| a.model_path == b.model_path);

        let total = targets.len();
        if total == 0 {
            return (0, 0, 0);
        }

        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let cached_cnt = std::sync::atomic::AtomicUsize::new(0);
        let converted_cnt = std::sync::atomic::AtomicUsize::new(0);
        let err_cnt = std::sync::atomic::AtomicUsize::new(0);
        let n_workers = workers.clamp(1, 8).min(total);

        std::thread::scope(|s| {
            for _ in 0..n_workers {
                s.spawn(|| {
                    loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        let it = targets[idx];
                        let label = it.short_preset_label();
                        if find_cached_blend_glb(&it.model_path).is_some() {
                            cached_cnt.fetch_add(1, Ordering::Relaxed);
                            println!("[{:02}/{:02}] CACHED    {label}", idx + 1, total);
                            continue;
                        }
                        match convert_blend_to_cached_glb_cancellable(&it.model_path, None) {
                            Ok(glb) => {
                                converted_cnt.fetch_add(1, Ordering::Relaxed);
                                println!(
                                    "[{:02}/{:02}] CONVERTED {label} -> {}",
                                    idx + 1,
                                    total,
                                    glb.file_name().and_then(|s| s.to_str()).unwrap_or("glb")
                                );
                            }
                            Err(e) => {
                                err_cnt.fetch_add(1, Ordering::Relaxed);
                                eprintln!("[{:02}/{:02}] ERROR     {label}: {e}", idx + 1, total);
                            }
                        }
                    }
                });
            }
        });

        (
            cached_cnt.load(Ordering::Relaxed),
            converted_cnt.load(Ordering::Relaxed),
            err_cnt.load(Ordering::Relaxed),
        )
    }
    pub fn load_from_config(config: CatalogConfig) -> Self {
        let mut items = Vec::new();
        let mut seen_paths: HashSet<String> = HashSet::new();
        let mut connected_roots = 0usize;
        let mut missing_roots = Vec::new();

        for src in &config.sources {
            let root = PathBuf::from(src.root_path.trim());
            if !root.is_dir() {
                missing_roots.push(src.root_path.clone());
                continue;
            }
            connected_roots += 1;

            let unified_a = root.join("_unified").join("unified_catalog.json");
            let unified_b = root.join("unified_catalog.json");
            let manifest_path = if unified_a.is_file() {
                Some(unified_a)
            } else if unified_b.is_file() {
                Some(unified_b)
            } else {
                None
            };

            if let Some(mpath) = manifest_path {
                parse_unified_manifest(&root, &mpath, &src.label, &mut seen_paths, &mut items);
                discover_auxiliary_asset_indices(&root, &mut seen_paths, &mut items);
            } else {
                scan_generic_folder(&root, &src.label, &mut seen_paths, &mut items);
            }
        }

        items.sort_by(|a, b| {
            a.source_label
                .to_ascii_lowercase()
                .cmp(&b.source_label.to_ascii_lowercase())
                .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
        });

        let mut label_set = BTreeSet::new();
        for it in &items {
            label_set.insert(it.source_label.clone());
        }
        let source_labels: Vec<String> = label_set.into_iter().collect();

        let last_status = if config.sources.is_empty() {
            "연결된 카탈로그 없음 (빈 카탈로그 — '+ 폴더 연결'로 로컬 3D 폴더 추가 가능)".to_string()
        } else if !missing_roots.is_empty() {
            format!(
                "{}개 소스에서 {}개 3D 모델 로드 (미발견 경로 {}개)",
                connected_roots,
                items.len(),
                missing_roots.len()
            )
        } else {
            format!(
                "{}개 카탈로그에서 {}개 3D 모델 인덱스 완료",
                connected_roots,
                items.len()
            )
        };

        Self {
            config,
            items,
            source_labels,
            last_status,
        }
    }
}

fn percent_decode_utf8(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn resolve_manifest_path(root: &Path, raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("data:")
    {
        return None;
    }
    let cleaned = if let Some(rest) = trimmed.strip_prefix("file:///") {
        percent_decode_utf8(rest)
    } else if let Some(rest) = trimmed.strip_prefix("file://") {
        percent_decode_utf8(rest)
    } else {
        trimmed.to_string()
    };
    let p = PathBuf::from(&cleaned);
    let full = if p.is_absolute() { p } else { root.join(p) };
    Some(full)
}

fn parse_unified_manifest(
    root: &Path,
    manifest_path: &Path,
    fallback_label: &str,
    seen_paths: &mut HashSet<String>,
    out: &mut Vec<CatalogItem>,
) {
    let Ok(raw) = std::fs::read_to_string(manifest_path) else {
        return;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return;
    };
    let Some(arr) = val
        .get("items")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array())
    else {
        return;
    };

    for (idx, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };

        // Gather all candidate 3D paths from files_3d, external_path, extra_links[].href, open_href
        let mut raw_cands: Vec<&str> = Vec::new();
        if let Some(files) = obj.get("files_3d").and_then(|v| v.as_array()) {
            for f in files {
                if let Some(s) = f.as_str() {
                    raw_cands.push(s);
                }
            }
        }
        if let Some(s) = obj.get("external_path").and_then(|v| v.as_str()) {
            raw_cands.push(s);
        }
        if let Some(links) = obj.get("extra_links").and_then(|v| v.as_array()) {
            for lk in links {
                if let Some(s) = lk.get("href").and_then(|v| v.as_str()) {
                    raw_cands.push(s);
                }
            }
        }
        if let Some(s) = obj.get("open_href").and_then(|v| v.as_str()) {
            raw_cands.push(s);
        }

        let mut best: Option<(PathBuf, ModelFormat)> = None;
        for c in raw_cands {
            let Some(full) = resolve_manifest_path(root, c) else {
                continue;
            };
            let Some(fmt) = ModelFormat::from_path(&full) else {
                continue;
            };
            if !full.is_file() {
                continue;
            }
            if best
                .as_ref()
                .is_none_or(|(_, bf)| fmt.priority_rank() < bf.priority_rank())
            {
                best = Some((full, fmt));
            }
        }

        let Some((model_path, format)) = best else {
            continue;
        };

        let dedup_key = model_path.to_string_lossy().to_ascii_lowercase();
        if !seen_paths.insert(dedup_key) {
            continue;
        }

        let id = obj
            .get("id")
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("cat_{idx}"));
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(String::from)
            .unwrap_or_else(|| {
                model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Model")
                    .to_string()
            });
        let source_label = obj
            .get("source_label")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(fallback_label)
            .to_string();
        let category = obj
            .get("category")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let summary = obj
            .get("summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let thumb_path = obj
            .get("img")
            .and_then(|v| v.as_str())
            .or_else(|| obj.get("img_face").and_then(|v| v.as_str()))
            .and_then(|s| resolve_manifest_path(root, s))
            .filter(|p| p.is_file());

        let mut tags_joined = String::new();
        if let Some(tags) = obj.get("tags").and_then(|v| v.as_array()) {
            for t in tags {
                if let Some(ts) = t.as_str() {
                    tags_joined.push(' ');
                    tags_joined.push_str(ts);
                }
            }
        }
        let search_blob = format!(
            "{} {} {} {} {}",
            name,
            source_label,
            category,
            tags_joined,
            model_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
        )
        .to_ascii_lowercase();

        out.push(CatalogItem {
            id,
            name,
            source_label,
            category,
            summary,
            model_path,
            format,
            thumb_path,
            search_blob,
        });
    }
}

fn normalize_lexically(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[derive(Debug, Deserialize)]
struct AuxAssetIndex {
    #[serde(default)]
    assets: Vec<AuxAssetEntry>,
}

#[derive(Debug, Deserialize)]
struct AuxAssetEntry {
    #[serde(default)]
    path: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    kind: String,
    #[serde(rename = "type", default)]
    asset_type: String,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    model_preview: Option<String>,
}

/// Caches `read_dir` listings per parent directory so verifying 10,000+ catalog paths on NTFS/HDD
/// does 1 directory enumeration per folder instead of 20,000+ individual `stat` syscalls!
struct DirFileCache {
    dirs: std::collections::HashMap<PathBuf, HashSet<String>>,
}

impl DirFileCache {
    fn new() -> Self {
        Self {
            dirs: std::collections::HashMap::new(),
        }
    }

    fn is_file(&mut self, path: &Path) -> bool {
        let Some(parent) = path.parent() else {
            return path.is_file();
        };
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            return false;
        };
        let set = self.dirs.entry(parent.to_path_buf()).or_insert_with(|| {
            let mut s = HashSet::new();
            if let Ok(rd) = std::fs::read_dir(parent) {
                for ent in rd.flatten() {
                    if ent.file_type().map(|t| t.is_file()).unwrap_or(false) {
                        s.insert(ent.file_name().to_string_lossy().to_ascii_lowercase());
                    }
                }
            }
            s
        });
        set.contains(&fname.to_ascii_lowercase())
    }
}

/// Automatically discovers auxiliary game-export catalog indices under any connected catalog root
/// (e.g., `<root>/<subdir>/catalog/index.json` with `assets[].kind == "model"` and relative `.glb`
/// paths) so multi-thousand-model libraries load cleanly with zero hardcoded personal paths.
fn discover_auxiliary_asset_indices(
    root: &Path,
    seen_paths: &mut HashSet<String>,
    out: &mut Vec<CatalogItem>,
) {
    let Ok(rd) = std::fs::read_dir(root) else {
        return;
    };
    let mut subdirs: Vec<(String, PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.is_dir() {
                let name = e.file_name().to_string_lossy().to_string();
                let idx = p.join("catalog").join("index.json");
                if idx.is_file() {
                    return Some((name, idx));
                }
            }
            None
        })
        .collect();
    subdirs.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));

    let norm_root = normalize_lexically(root);
    let mut dir_cache = DirFileCache::new();
    for (dir_name, idx_path) in subdirs {
        let Some(cat_dir) = idx_path.parent() else {
            continue;
        };
        let Ok(raw_bytes) = std::fs::read(&idx_path) else {
            continue;
        };
        let Ok(parsed) = serde_json::from_slice::<AuxAssetIndex>(&raw_bytes) else {
            continue;
        };
        let source_label = if dir_name.eq_ignore_ascii_case("fallendoll") {
            "Fallen Doll".to_string()
        } else {
            dir_name.clone()
        };

        for (i, entry) in parsed.assets.into_iter().enumerate() {
            if !entry.kind.eq_ignore_ascii_case("model") {
                continue;
            }
            let Some(rel_file) = entry.file.as_deref().map(str::trim).filter(|s| !s.is_empty())
            else {
                continue;
            };
            let full = normalize_lexically(&cat_dir.join(rel_file));
            if !full.starts_with(&norm_root) {
                continue;
            }
            let Some(format) = ModelFormat::from_path(&full) else {
                continue;
            };
            if !dir_cache.is_file(&full) {
                continue;
            }
            let dedup_key = full.to_string_lossy().to_ascii_lowercase();
            if !seen_paths.insert(dedup_key) {
                continue;
            }

            let name = if !entry.name.trim().is_empty() {
                entry.name.trim().to_string()
            } else {
                full.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Model")
                    .to_string()
            };
            // Derive readable category like "SkeletalMesh · Characters/ADA" from Unreal package path
            let sub_cat = entry
                .path
                .split("/Content/")
                .nth(1)
                .map(|rest| {
                    let parts: Vec<&str> = rest.split('/').collect();
                    if parts.len() >= 2 {
                        format!("{}/{}", parts[0], parts[1])
                    } else {
                        parts.first().copied().unwrap_or("").to_string()
                    }
                })
                .unwrap_or_default();
            let category = match (entry.asset_type.trim(), sub_cat.as_str()) {
                ("", "") => "3D 모델".to_string(),
                (t, "") => t.to_string(),
                ("", s) => s.to_string(),
                (t, s) => format!("{t} · {s}"),
            };
            let thumb_path = entry
                .model_preview
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|rel| normalize_lexically(&cat_dir.join(rel)))
                .filter(|p| p.starts_with(&norm_root) && dir_cache.is_file(p));
            let search_blob = format!(
                "{} {} {} {} {}",
                name,
                source_label,
                category,
                entry.path,
                full.file_name().and_then(|s| s.to_str()).unwrap_or("")
            )
            .to_ascii_lowercase();

            out.push(CatalogItem {
                id: format!("aux_{dir_name}_{i}"),
                name,
                source_label: source_label.clone(),
                category,
                summary: entry.path,
                model_path: full,
                format,
                thumb_path,
                search_blob,
            });
        }
    }
}

fn scan_generic_folder(
    root: &Path,
    label: &str,
    seen_paths: &mut HashSet<String>,
    out: &mut Vec<CatalogItem>,
) {
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    let mut visited = 0usize;

    while let Some((dir, depth)) = stack.pop() {
        if visited >= MAX_GENERIC_SCAN_FILES {
            break;
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            if visited >= MAX_GENERIC_SCAN_FILES {
                break;
            }
            let p = ent.path();
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if depth < MAX_GENERIC_SCAN_DEPTH {
                    let dname = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if !matches!(
                        dname.as_str(),
                        ".git" | "target" | "node_modules" | "_archive" | ".venv" | "__pycache__"
                    ) {
                        stack.push((p, depth + 1));
                    }
                }
                continue;
            }
            let Some(format) = ModelFormat::from_path(&p) else {
                continue;
            };
            let dedup_key = p.to_string_lossy().to_ascii_lowercase();
            if !seen_paths.insert(dedup_key) {
                continue;
            }
            visited += 1;

            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Model")
                .to_string();
            let category = p
                .parent()
                .and_then(|pp| pp.strip_prefix(root).ok())
                .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "로컬 폴더".to_string());
            let search_blob = format!(
                "{} {} {} {}",
                name,
                label,
                category,
                p.file_name().and_then(|s| s.to_str()).unwrap_or("")
            )
            .to_ascii_lowercase();

            out.push(CatalogItem {
                id: format!("folder_{visited}"),
                name,
                source_label: label.to_string(),
                category,
                summary: p.to_string_lossy().to_string(),
                model_path: p,
                format,
                thumb_path: None,
                search_blob,
            });
        }
    }
}

struct BlendChildGuard(Child);

impl Drop for BlendChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Deterministic FNV-1a 64-bit cache key for a `.blend` file's path + size + mtime.
fn blend_cache_key(blend_path: &Path) -> Result<String, String> {
    let meta =
        std::fs::metadata(blend_path).map_err(|e| format!("cannot stat blend file: {e}"))?;
    let size = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let key_str = format!(
        "v5_orm_pose_alpha|{}|{}|{}",
        blend_path.to_string_lossy().to_ascii_lowercase(),
        size,
        mtime
    );
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key_str.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let stem: String = blend_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("blend")
        .chars()
        .take(36)
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Ok(format!("{stem}_{h:016x}.glb"))
}

const STATIC_BLEND_TO_GLB_DRIVER: &str = r#"
import bpy, json, os, sys
import numpy as np

argv = sys.argv
params_path = argv[argv.index("--") + 1]
with open(params_path, "r", encoding="utf-8") as f:
    params = json.load(f)

out_glb = params["out_glb"]

# 1. Keep visible character meshes and their parent armatures; drop cameras, lights, hidden LODs/props/VFX/shadows
keep = set()
for o in bpy.data.objects:
    if o.type in ("MESH", "ARMATURE") and o.visible_get() and not o.hide_render:
        lname = o.name.lower()
        if any(k in lname for k in ("hairshadow", "eyeshadow", "shadowproxy", "vfxpart", "_skill_")) or lname.startswith("s_wpn_"):
            continue
        if o.type == "MESH":
            slot_names = [ms.material.name.lower() for ms in o.material_slots if ms.material]
            if slot_names and all(sn.startswith("defaulthgmaterial") or sn.startswith("outline_") for sn in slot_names):
                continue
        keep.add(o)

# Fallback if everything was hidden in viewport: keep all non-shadowProxy MESH/ARMATURE
if not any(o.type == "MESH" for o in keep):
    for o in bpy.data.objects:
        lname = o.name.lower()
        if o.type in ("MESH", "ARMATURE") and not any(k in lname for k in ("shadowproxy", "hairshadow", "eyeshadow", "vfxpart")):
            keep.add(o)

for o in list(keep):
    p = o.parent
    while p:
        keep.add(p)
        p = p.parent

for o in list(bpy.data.objects):
    if o not in keep:
        bpy.data.objects.remove(o, do_unlink=True)

# 2. Strip SOLIDIFY outline modifiers, Outline_* material slots, coplanar duplicate combat-overlay slots,
#    pure-transparent helper slots, VFX-LUT-only blended slots, and non-albedo UE5/Unity vertex colors!
for o in bpy.data.objects:
    if o.type != "MESH":
        continue
    for mod in list(o.modifiers):
        if mod.type == "SOLIDIFY" or "outline" in mod.name.lower():
            o.modifiers.remove(mod)

    me = o.data
    slot_boxes = {}
    for p in me.polygons:
        si = p.material_index
        if si not in slot_boxes:
            slot_boxes[si] = [1e9, -1e9, 1e9, -1e9, 1e9, -1e9, 0]
        b = slot_boxes[si]
        b[6] += 1
        for vi in p.vertices:
            v = me.vertices[vi].co
            if v.x < b[0]: b[0] = v.x
            if v.x > b[1]: b[1] = v.x
            if v.y < b[2]: b[2] = v.y
            if v.y > b[3]: b[3] = v.y
            if v.z < b[4]: b[4] = v.z
            if v.z > b[5]: b[5] = v.z

    drop_slot_indices = set()
    for si in range(len(o.material_slots)):
        m = o.material_slots[si].material
        if not m:
            continue
        mn = m.name.lower()
        if mn.startswith("outline_") or mn.startswith("defaulthgmaterial"):
            drop_slot_indices.add(si)
            continue
        if "equip" in mn and mn.endswith("_b02") and si in slot_boxes:
            b_eq = slot_boxes[si]
            for sj, b_bd in slot_boxes.items():
                if sj == si or b_bd[6] < 200 or b_eq[6] < 200:
                    continue
                mj = o.material_slots[sj].material
                if mj and "body01_a04" in mj.name.lower():
                    if max(abs(b_eq[k] - b_bd[k]) for k in range(6)) < 0.045:
                        drop_slot_indices.add(si)
                        break

    for si in range(len(o.material_slots)):
        m = o.material_slots[si].material
        if not m or not m.use_nodes or not m.node_tree:
            continue
        nt = m.node_tree
        nodes = nt.nodes
        imgs_here = [n.image for n in nodes if n.type == "TEX_IMAGE" and n.image]
        has_transp = any(n.type == "BSDF_TRANSPARENT" for n in nodes)
        has_lit = any(n.type in ("BSDF_PRINCIPLED", "EMISSION", "BSDF_DIFFUSE", "BSDF_GLOSSY") for n in nodes)
        if has_transp and not has_lit and not imgs_here:
            drop_slot_indices.add(si)
            continue
        blend_m = getattr(m, "surface_render_method", getattr(m, "blend_method", ""))
        if blend_m == "BLENDED" and imgs_here:
            im_names = [im.name.lower() for im in imgs_here]
            has_fx_color = any("t_fx_color" in n or "t_fx_" in n for n in im_names)
            has_real_diffuse = any(
                (os.path.splitext(n)[0].endswith("_d") or "_albedo" in n or "_basecolor" in n)
                and "t_fx_" not in n
                for n in im_names
            )
            if has_fx_color and not has_real_diffuse:
                drop_slot_indices.add(si)

    if drop_slot_indices:
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(me)
        to_del = [f for f in bm.faces if f.material_index in drop_slot_indices]
        if to_del:
            bmesh.ops.delete(bm, geom=to_del, context="FACES")
            bm.to_mesh(me)
        bm.free()
        for idx in sorted(drop_slot_indices, reverse=True):
            if idx < len(o.material_slots):
                o.active_material_index = idx
                bpy.context.view_layer.objects.active = o
                bpy.ops.object.material_slot_remove()

    # Strip non-albedo UE5/Unity outline/shadow vertex colors (e.g. _UE_COLOR_0) so glTF COLOR_0 never yellows/blotches!
    while len(me.color_attributes) > 0:
        me.color_attributes.remove(me.color_attributes[0])

# Reset rogue pose-mode pelvis/root knockdowns (e.g. Endfield NPCs with -1m/90deg Bip001_Pelvis pose offsets)
# and pair-zero any parent EMPTY axis wrapper (+90deg X) whose descendant meshes are already Z-up (rot_x ~ 0),
# while preserving clean A-pose arm rotations!
for o in bpy.data.objects:
    if o.type == "ARMATURE" and o.pose:
        pelvis_reset = False
        for pb in o.pose.bones:
            bn = pb.name.lower()
            if any(k in bn for k in ("pelvis", "hips", "root")) or bn == "bip001":
                if pb.location.length > 0.20 or abs(pb.rotation_quaternion.w) < 0.85:
                    pb.location = (0.0, 0.0, 0.0)
                    pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
                    pb.rotation_euler = (0.0, 0.0, 0.0)
                    pb.scale = (1.0, 1.0, 1.0)
                    pelvis_reset = True
        if pelvis_reset:
            anc = o.parent
            while anc is not None:
                if anc.type == "EMPTY" and abs(anc.rotation_euler[0] - 1.5707963) < 0.08:
                    child_meshes = [c for c in bpy.data.objects if c.type == "MESH" and c.parent == o]
                    if child_meshes and all(abs(c.rotation_euler[0]) < 0.15 for c in child_meshes):
                        anc.rotation_euler = (0.0, 0.0, 0.0)
                anc = anc.parent

def find_images(mat):
    imgs = []
    seen = set()
    if mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and n.image.name not in seen:
                seen.add(n.image.name)
                imgs.append(n.image)
            elif n.type == "GROUP" and n.node_tree:
                for gn in n.node_tree.nodes:
                    if gn.type == "TEX_IMAGE" and gn.image and gn.image.name not in seen:
                        seen.add(gn.image.name)
                        imgs.append(gn.image)
    return imgs

def is_excluded_albedo(im_name):
    n = im_name.lower()
    stem = os.path.splitext(n)[0]
    bad_tokens = (
        "_lut", "_rd", "_rs", "_sdf", "_ao", "_dynao", "_mra", "_hn", "_efmask",
        "_anisomask", "_wetmask", "_lbmask", "t_fx_", "basemap_black", "basemap_white",
        "common_face", "common_cloth", "common_hair", "common_body", "eyeshadow", "hairshadow",
        "hairline",
    )
    if any(b in n for b in bad_tokens):
        return True
    if any(stem.endswith(s) for s in ("_n", "_normal", "_nrm", "_p", "_e", "_m", "_mc", "_st")):
        return True
    return False

def pick_albedo(imgs):
    for suf in ("_d_srgb", "_d", "_albedo", "_basecolor", "_diff", "_bc", "_col"):
        for im in imgs:
            if is_excluded_albedo(im.name):
                continue
            stem = os.path.splitext(im.name.lower())[0]
            if stem.endswith(suf):
                return im
    for im in imgs:
        if not is_excluded_albedo(im.name):
            return im
    return None

def pick_normal(imgs):
    for im in imgs:
        n = im.name.lower()
        stem = os.path.splitext(n)[0]
        if "_hn" in n or "t_fx_" in n or "flag_fabricflow" in n:
            continue
        if stem.endswith("_n") or stem.endswith("_normal") or stem.endswith("_nrm"):
            return im
    return None

def pick_suffix(imgs, suffixes):
    for suf in suffixes:
        for im in imgs:
            stem = os.path.splitext(im.name.lower())[0]
            if stem.endswith(suf):
                return im
    return None

def extract_fallback_rgb(mat):
    if not (mat.use_nodes and mat.node_tree):
        return (0.75, 0.75, 0.78)
    for n in mat.node_tree.nodes:
        if n.type == "RGB":
            c = n.outputs[0].default_value
            return (float(c[0]), float(c[1]), float(c[2]))
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            c = n.inputs["Base Color"].default_value
            if abs(c[0] - 0.8) > 0.02 or abs(c[1] - 0.8) > 0.02 or abs(c[2] - 0.8) > 0.02:
                return (float(c[0]), float(c[1]), float(c[2]))
    for n in mat.node_tree.nodes:
        if n.type == "EMISSION":
            c = n.inputs["Color"].default_value
            if abs(c[0] - 1.0) > 0.02 or abs(c[1] - 1.0) > 0.02 or abs(c[2] - 1.0) > 0.02:
                return (float(c[0]), float(c[1]), float(c[2]))
    return (0.75, 0.75, 0.78)

def make_opengl_xyz_normal(normal_img, flip_green):
    try:
        W, H = normal_img.size
        if W <= 0 or H <= 0:
            return normal_img
        px = np.empty(W * H * 4, dtype=np.float32)
        normal_img.pixels.foreach_get(px)
        px = px.reshape(H, W, 4)
        is_bc5 = float(px[..., 2].mean()) < 0.15
        if not is_bc5 and not flip_green:
            return normal_img
        if is_bc5:
            nx = np.clip(px[..., 0] * px[..., 3], 0.0, 1.0) * 2.0 - 1.0
            ny = np.clip(px[..., 1], 0.0, 1.0) * 2.0 - 1.0
            if flip_green:
                ny = -ny
            nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
        else:
            nx = np.clip(px[..., 0], 0.0, 1.0) * 2.0 - 1.0
            ny = np.clip(px[..., 1], 0.0, 1.0) * 2.0 - 1.0
            if flip_green:
                ny = -ny
            nz = np.clip(px[..., 2], 0.0, 1.0) * 2.0 - 1.0
        out_n = np.ones((H, W, 4), dtype=np.float32)
        out_n[..., 0] = nx * 0.5 + 0.5
        out_n[..., 1] = ny * 0.5 + 0.5
        out_n[..., 2] = nz * 0.5 + 0.5
        rec_name = normal_img.name + ("_glN" if flip_green else "_xyzN")
        rec_im = bpy.data.images.get(rec_name) or bpy.data.images.new(rec_name, W, H, alpha=False, float_buffer=False)
        rec_im.colorspace_settings.name = "Non-Color"
        rec_im.pixels.foreach_set(out_n.ravel())
        rec_im.pack()
        return rec_im
    except Exception:
        return normal_img

def pack_endfield_p_to_orm(p_img):
    # Endfield HGRP _P.png: R=Metallic, G=Spec, B=AO/ShadowMask, A=Smoothness -> glTF ORM: R=AO, G=Roughness(1-A), B=Metallic(R)
    try:
        W, H = p_img.size
        if W <= 0 or H <= 0:
            return None
        rec_name = p_img.name + "_orm"
        existing = bpy.data.images.get(rec_name)
        if existing is not None:
            return existing
        px = np.empty(W * H * 4, dtype=np.float32)
        p_img.pixels.foreach_get(px)
        px = px.reshape(H, W, 4)
        orm = np.ones((H, W, 4), dtype=np.float32)
        orm[..., 0] = np.clip(px[..., 2], 0.0, 1.0)         # R = AO
        orm[..., 1] = np.clip(1.0 - px[..., 3], 0.04, 1.0)  # G = Roughness
        orm[..., 2] = np.clip(px[..., 0], 0.0, 1.0)         # B = Metallic
        rec_im = bpy.data.images.new(rec_name, W, H, alpha=False, float_buffer=False)
        rec_im.colorspace_settings.name = "Non-Color"
        rec_im.pixels.foreach_set(orm.ravel())
        rec_im.pack()
        return rec_im
    except Exception:
        return None

def has_meaningful_alpha_cutout(albedo_img, mat):
    try:
        W, H = albedo_img.size
        if W <= 0 or H <= 0:
            return False
        px = np.empty(W * H * 4, dtype=np.float32)
        albedo_img.pixels.foreach_get(px)
        px = px.reshape(H, W, 4)
        uv_alphas = []
        for o in bpy.data.objects:
            if o.type != "MESH" or not o.data or not o.data.uv_layers.active:
                continue
            slot_idxs = {si for si, ms in enumerate(o.material_slots) if ms.material == mat}
            if not slot_idxs:
                continue
            uv_data = o.data.uv_layers.active.data
            for poly in o.data.polygons:
                if poly.material_index not in slot_idxs:
                    continue
                for li in poly.loop_indices:
                    u, v = uv_data[li].uv
                    ix = int(u * W) % W
                    iy = int(v * H) % H
                    uv_alphas.append(px[iy, ix, 3])
        if uv_alphas:
            a = np.asarray(uv_alphas, dtype=np.float32)
            # Packed Endfield/Silver Palace hair shading masks have alpha_min >= 19/255 (~0.075)
            # and ZERO truly transparent pixels (< 0.06); require real cutout transparency!
            frac_zero = float((a < 0.06).mean())
            frac_cut = float((a < 0.45).mean())
            frac_opaque = float((a >= 0.50).mean())
            return (frac_zero > 0.005) and (0.005 < frac_cut < 0.85) and (frac_opaque >= 0.15)
        a = px[..., 3].ravel()
        frac_zero = float((a < 0.06).mean())
        frac_cut = float((a < 0.45).mean())
        frac_opaque = float((a >= 0.50).mean())
        return (frac_zero > 0.005) and (0.005 < frac_cut < 0.85) and (frac_opaque >= 0.15)
    except Exception:
        return False

def get_gltf_ao_group():
    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is None:
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return grp

used_mats = set()
for o in bpy.data.objects:
    if o.type == "MESH":
        for ms in o.material_slots:
            if ms.material:
                used_mats.add(ms.material)

for mat in used_mats:
    already_pbr = False
    if mat.use_nodes and mat.node_tree:
        out_n = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out_n and out_n.inputs["Surface"].is_linked:
            src = out_n.inputs["Surface"].links[0].from_node
            if src.type == "BSDF_PRINCIPLED" and src.inputs["Base Color"].is_linked:
                already_pbr = True
    if already_pbr:
        continue

    orig_blend = getattr(mat, "surface_render_method", getattr(mat, "blend_method", "DITHERED"))
    orig_has_transp = False
    orig_has_alpha_link = False
    orig_flips_normal_g = False
    if mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_TRANSPARENT":
                orig_has_transp = True
            if n.type == "MATH" and n.operation == "SUBTRACT" and abs(n.inputs[0].default_value - 1.0) < 0.05:
                orig_flips_normal_g = True
        for l in mat.node_tree.links:
            if l.from_socket.name == "Alpha" and l.from_node.type == "TEX_IMAGE":
                orig_has_alpha_link = True

    imgs = find_images(mat)
    lname = mat.name.lower()
    is_silver_palace = lname.startswith("mi_")
    fallback_rgb = extract_fallback_rgb(mat)

    albedo_img = pick_albedo(imgs)
    normal_img = pick_normal(imgs)
    mra_img = pick_suffix(imgs, ["_mra"])
    ef_p_img = pick_suffix(imgs, ["_p"]) if not is_silver_palace else None

    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if any(k in lname for k in ("skin", "face")):
        bsdf.inputs["Roughness"].default_value = 0.48
        bsdf.inputs["Metallic"].default_value = 0.0
    elif "hair" in lname:
        bsdf.inputs["Roughness"].default_value = 0.42
        bsdf.inputs["Metallic"].default_value = 0.0
    elif any(k in lname for k in ("iris", "pupil", "eye")):
        bsdf.inputs["Roughness"].default_value = 0.16
        bsdf.inputs["Metallic"].default_value = 0.0
    else:
        bsdf.inputs["Roughness"].default_value = 0.52
        bsdf.inputs["Metallic"].default_value = 0.08

    tex_albedo = None
    if albedo_img is not None:
        try:
            albedo_img.colorspace_settings.name = "sRGB"
        except Exception:
            pass
        tex_albedo = nt.nodes.new("ShaderNodeTexImage")
        tex_albedo.image = albedo_img
        nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (fallback_rgb[0], fallback_rgb[1], fallback_rgb[2], 1.0)

    # Wire TRUE glTF 2.0 ORM (R=AO, G=Roughness, B=Metallic):
    # - Silver Palace `_MRA` is already in glTF ORM order (empirically verified across all heroes!)
    # - Endfield `_P` is (R=Metal, G=Spec, B=AO, A=Smoothness) -> packed into ORM (R=B, G=1-A, B=R)
    orm_img = None
    if mra_img is not None:
        orm_img = mra_img
    elif ef_p_img is not None and "hair" not in lname:
        orm_img = pack_endfield_p_to_orm(ef_p_img)

    if orm_img is not None:
        try:
            orm_img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        tex_orm = nt.nodes.new("ShaderNodeTexImage")
        tex_orm.image = orm_img
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
        gltf_ao = nt.nodes.new("ShaderNodeGroup")
        gltf_ao.node_tree = get_gltf_ao_group()
        nt.links.new(sep.outputs["Red"], gltf_ao.inputs["Occlusion"])

    if normal_img is not None:
        try:
            normal_img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        fixed_n = make_opengl_xyz_normal(normal_img, flip_green=(orig_flips_normal_g or is_silver_palace))
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = fixed_n
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if any(k in lname for k in ("cornea", "glass")):
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        bsdf.inputs["Base Color"].default_value = (0.95, 0.98, 1.0, 1.0)
        bsdf.inputs["Alpha"].default_value = 0.14
        bsdf.inputs["Roughness"].default_value = 0.06
        for l in list(bsdf.inputs["Base Color"].links):
            nt.links.remove(l)
    elif any(k in lname for k in ("lashshadow", "irisring")):
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if tex_albedo is not None:
            nt.links.new(tex_albedo.outputs["Alpha"], bsdf.inputs["Alpha"])
        else:
            bsdf.inputs["Alpha"].default_value = 0.0
    elif orig_blend == "BLENDED" and tex_albedo is not None:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        nt.links.new(tex_albedo.outputs["Alpha"], bsdf.inputs["Alpha"])
    elif (orig_has_transp and orig_has_alpha_link) and tex_albedo is not None and has_meaningful_alpha_cutout(albedo_img, mat):
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = 0.333
        math_cut = nt.nodes.new("ShaderNodeMath")
        math_cut.operation = "GREATER_THAN"
        math_cut.inputs[1].default_value = 0.333
        nt.links.new(tex_albedo.outputs["Alpha"], math_cut.inputs[0])
        nt.links.new(math_cut.outputs["Value"], bsdf.inputs["Alpha"])
    else:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        bsdf.inputs["Alpha"].default_value = 1.0

os.makedirs(os.path.dirname(out_glb), exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=out_glb,
    export_format="GLB",
    export_yup=True,
    export_skins=True,
    export_all_influences=False,
    export_morph=True,
    export_normals=True,
    export_tangents=True,
    export_vertex_color="NONE",
    export_materials="EXPORT",
    export_image_format="AUTO",
    export_cameras=False,
    export_lights=False,
)
"#;

/// Returns an existing cached `.glb` for `blend_path` immediately if up-to-date, or `None` if conversion is needed.
pub fn find_cached_blend_glb(blend_path: &Path) -> Option<PathBuf> {
    let fname = blend_cache_key(blend_path).ok()?;
    let cache_path = CatalogConfig::config_base_dir()
        .join("Sessions")
        .join("CatalogCache")
        .join(fname);
    if cache_path.is_file()
        && std::fs::metadata(&cache_path)
            .map(|m| m.len() > 256)
            .unwrap_or(false)
    {
        Some(cache_path)
    } else {
        None
    }
}

/// Converts a `.blend` file to a cached Y-up glTF 2.0 `.glb` under `Sessions/CatalogCache/` using
/// a static Python driver + JSON parameter file (zero script interpolation) and RAII `BlendChildGuard`.
pub fn convert_blend_to_cached_glb_cancellable(
    blend_path: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, String> {
    if !blend_path.is_file() {
        return Err(format!("blend file not found: {}", blend_path.display()));
    }
    if let Some(cached) = find_cached_blend_glb(blend_path) {
        return Ok(cached);
    }
    let blender = find_blender_executable()
        .ok_or_else(|| "Blender 5.x 실행 파일을 찾지 못해 .blend 변환을 수행할 수 없습니다.".to_string())?;

    let cache_dir = CatalogConfig::config_base_dir()
        .join("Sessions")
        .join("CatalogCache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| format!("create CatalogCache dir: {e}"))?;
    let fname = blend_cache_key(blend_path)?;
    let final_glb = cache_dir.join(&fname);

    let td = tempfile::tempdir().map_err(|e| format!("create temp dir for blend convert: {e}"))?;
    let script_path = td.path().join("convert_blend_to_glb.py");
    let params_path = td.path().join("params.json");
    let tmp_glb = td.path().join(&fname);

    std::fs::write(&script_path, STATIC_BLEND_TO_GLB_DRIVER)
        .map_err(|e| format!("write converter script: {e}"))?;
    let params_json = json!({
        "out_glb": tmp_glb.to_string_lossy(),
    });
    std::fs::write(
        &params_path,
        serde_json::to_string_pretty(&params_json).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write converter params: {e}"))?;

    let mut guard = BlendChildGuard(
        Command::new(&blender)
            .arg("-b")
            .arg(blend_path)
            .arg("--python-exit-code")
            .arg("1")
            .arg("--python")
            .arg(&script_path)
            .arg("--")
            .arg(&params_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn Blender converter: {e}"))?,
    );

    let deadline = Instant::now() + BLEND_CONVERT_TIMEOUT;
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err("Blender .blend 변환이 취소되었습니다.".into());
        }
        match guard.0.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    let mut err_txt = String::new();
                    if let Some(mut se) = guard.0.stderr.take() {
                        use std::io::Read;
                        let _ = se.read_to_string(&mut err_txt);
                    }
                    let tail: String = err_txt
                        .lines()
                        .rev()
                        .take(5)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join(" | ");
                    return Err(format!("Blender 변환 실패({status}): {tail}"));
                }
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    return Err("Blender .blend 변환 시간 초과 (120초)".into());
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("Blender 프로세스 대기 오류: {e}")),
        }
    }

    if !tmp_glb.is_file() {
        return Err("Blender 변환 완료 후 .glb 출력 파일이 생성되지 않았습니다.".into());
    }
    // Atomically move/copy into CatalogCache
    let mut staged = tempfile::NamedTempFile::new_in(&cache_dir)
        .map_err(|e| format!("stage cached glb: {e}"))?;
    {
        let mut src_f =
            std::fs::File::open(&tmp_glb).map_err(|e| format!("open converted glb: {e}"))?;
        std::io::copy(&mut src_f, &mut staged).map_err(|e| format!("copy converted glb: {e}"))?;
        staged
            .as_file()
            .sync_all()
            .map_err(|e| format!("sync cached glb: {e}"))?;
    }
    staged
        .persist(&final_glb)
        .map_err(|e| format!("persist cached glb: {}", e.error))?;
    Ok(final_glb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_catalog_default_and_config_roundtrip() {
        let empty = CatalogIndex::load_from_config(CatalogConfig::default());
        assert!(empty.items.is_empty());
        assert!(empty.source_labels.is_empty());

        let td = tempfile::tempdir().expect("tempdir");
        let cfg_path = td.path().join("catalog_sources.local.json");
        let cfg = CatalogConfig {
            version: 1,
            sources: vec![CatalogSourceEntry {
                label: "Sample".into(),
                root_path: td.path().to_string_lossy().to_string(),
            }],
        };
        cfg.save_atomic(&cfg_path).expect("save catalog config");
        let loaded = CatalogConfig::load_from(&cfg_path).expect("load catalog config");
        assert_eq!(loaded, cfg);
    }

    #[test]
    fn parses_unified_manifest_and_generic_folder_with_utf8_file_urls() {
        let td = tempfile::tempdir().expect("tempdir");
        let root = td.path();
        let sub = root.join("char_ko").join("여캐");
        std::fs::create_dir_all(&sub).unwrap();
        let glb_p = sub.join("hero.glb");
        let blend_p = sub.join("hero.blend");
        let thumb_p = root.join("thumb.png");
        std::fs::write(&glb_p, b"glTF_dummy").unwrap();
        std::fs::write(&blend_p, b"BLENDER_dummy").unwrap();
        std::fs::write(&thumb_p, b"PNG_dummy").unwrap();

        let unified_dir = root.join("_unified");
        std::fs::create_dir_all(&unified_dir).unwrap();
        let file_url = format!(
            "file:///{}/char_ko/%EC%97%AC%EC%BA%90/hero.glb",
            root.to_string_lossy().replace('\\', "/")
        );
        let manifest = json!({
            "items": [
                {
                    "id": "hero_1",
                    "name": "테스트 캐릭터",
                    "source_label": "테스트 소스",
                    "category": "캐릭터",
                    "img": "thumb.png",
                    "files_3d": [blend_p.to_string_lossy(), file_url],
                    "tags": ["hero", "glb"]
                }
            ]
        });
        std::fs::write(
            unified_dir.join("unified_catalog.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let cfg = CatalogConfig {
            version: 1,
            sources: vec![CatalogSourceEntry {
                label: "ManifestRoot".into(),
                root_path: root.to_string_lossy().to_string(),
            }],
        };
        let index = CatalogIndex::load_from_config(cfg);
        assert_eq!(index.items.len(), 1);
        assert_eq!(index.items[0].format, ModelFormat::Glb, "must prefer direct GLB over BLEND");
        assert_eq!(index.items[0].source_label, "테스트 소스");
        assert!(index.items[0].thumb_path.is_some());

        // Generic folder scan test (no unified_catalog.json)
        let td2 = tempfile::tempdir().expect("tempdir2");
        let f_obj = td2.path().join("prop.obj");
        std::fs::write(&f_obj, b"v 0 0 0\n").unwrap();
        let idx2 = CatalogIndex::load_from_config(CatalogConfig {
            version: 1,
            sources: vec![CatalogSourceEntry {
                label: "PlainDir".into(),
                root_path: td2.path().to_string_lossy().to_string(),
            }],
        });
        assert_eq!(idx2.items.len(), 1);
        assert_eq!(idx2.items[0].format, ModelFormat::Obj);
    }

    #[test]
    fn classifies_endfield_and_silver_palace_presets_excluding_weapons_and_monsters() {
        let td = tempfile::tempdir().expect("tempdir");
        let root = td.path();
        for rel in [
            "ef_xaihi.blend",
            "ef_laevat.blend",
            "ef_wpn.fbx",
            "ef_mob.fbx",
            "sp_faessy.blend",
            "sp_ashley_asst.blend",
            "sp_wpn.glb",
        ] {
            std::fs::write(root.join(rel), b"dummy").unwrap();
        }
        let unified_dir = root.join("_unified");
        std::fs::create_dir_all(&unified_dir).unwrap();
        let manifest = json!({
            "items": [
                {
                    "id": "ef_char_chr_0011",
                    "name": "자이히 / Xaihi (chr_0011)",
                    "source_label": "엔드필드",
                    "category": "플레이어블 캐릭터 (.blend + NPR)",
                    "files_3d": ["ef_xaihi.blend"]
                },
                {
                    "id": "laevatain_merged",
                    "name": "레바테인 / Laevatain (chr_0016 · 교차 출처 병합)",
                    "source_label": "레바테인 (엔드필드 + Face Catalog 병합)",
                    "category": "다온 본체 기반 · 교차 출처 병합",
                    "extra_links": [{"label": "통합 NPR .blend", "href": "ef_laevat.blend"}]
                },
                {
                    "id": "endfield_fbx_wpn_sword_0003",
                    "name": "wpn_sword_0003",
                    "source_label": "엔드필드",
                    "category": "무기",
                    "files_3d": ["ef_wpn.fbx"]
                },
                {
                    "id": "endfield_fbx_eny_0007",
                    "name": "eny_0007",
                    "source_label": "엔드필드",
                    "category": "적 · 몬스터",
                    "files_3d": ["ef_mob.fbx"]
                },
                {
                    "id": "sp_hero_Faessy_Default",
                    "name": "Faessy (Default)",
                    "source_label": "실버 팰리스",
                    "category": "히어로 캐릭터 (.blend + NPR)",
                    "files_3d": ["sp_faessy.blend"]
                },
                {
                    "id": "sp_hero_Ashley_Assistant",
                    "name": "Ashley (Assistant)",
                    "source_label": "실버 팰리스",
                    "category": "히어로 캐릭터 (.blend + NPR)",
                    "files_3d": ["sp_ashley_asst.blend"]
                },
                {
                    "id": "silver_palace_preview_wpn",
                    "name": "SK_FaessyDefault_C_WaterGun01",
                    "source_label": "실버 팰리스",
                    "category": "히어로 · weapons",
                    "files_3d": ["sp_wpn.glb"]
                }
            ]
        });
        std::fs::write(
            unified_dir.join("unified_catalog.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let index = CatalogIndex::load_from_config(CatalogConfig {
            version: 1,
            sources: vec![CatalogSourceEntry {
                label: "Test".into(),
                root_path: root.to_string_lossy().to_string(),
            }],
        });
        let ef = index.preset_indices(CatalogPresetGroup::Endfield);
        let sp = index.preset_indices(CatalogPresetGroup::SilverPalace);
        assert_eq!(ef.len(), 2, "must include ef_char_* and laevatain_merged only");
        assert_eq!(sp.len(), 2, "must include sp_hero_* only");
        let ef_labels: Vec<String> = ef.iter().map(|&i| index.items[i].short_preset_label()).collect();
        let sp_labels: Vec<String> = sp.iter().map(|&i| index.items[i].short_preset_label()).collect();
        assert_eq!(ef_labels, vec!["레바테인", "자이히"]);
        assert_eq!(sp_labels, vec!["Ashley (Assistant)", "Faessy"]);
    }

    #[test]
    fn discovers_and_scans_psa_endfield_bin_and_bvh_motion_groups() {
        let td = tempfile::tempdir().expect("tempdir");
        let root = td.path();
        let sp_hero = root
            .join("silver_palace")
            .join("animations")
            .join("psa")
            .join("SilverPalace")
            .join("Content")
            .join("ArtRes")
            .join("AnimRes")
            .join("Hero")
            .join("Faessy")
            .join("Battle");
        std::fs::create_dir_all(&sp_hero).unwrap();
        std::fs::write(sp_hero.join("AN_Faessy_Idle.psa"), b"ANIMHEAD").unwrap();

        let ef_dir = root
            .join("endfield")
            .join("animations")
            .join("decoded_bin")
            .join("chr_0002_endminm");
        std::fs::create_dir_all(&ef_dir).unwrap();
        std::fs::write(ef_dir.join("A_actor_endminm_idle.bin"), b"0000").unwrap();

        let bvh_file = root.join("dance.bvh");
        std::fs::write(&bvh_file, b"HIERARCHY").unwrap();
        let unified_dir = root.join("_unified");
        std::fs::create_dir_all(&unified_dir).unwrap();
        let manifest = json!({
            "items": [{
                "id": "own_dance",
                "name": "테스트 춤",
                "source_label": "자체",
                "category": "모션",
                "files_3d": ["dance.bvh"]
            }]
        });
        std::fs::write(
            unified_dir.join("unified_catalog.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let cfg = CatalogConfig {
            version: 1,
            sources: vec![CatalogSourceEntry {
                label: "Test".into(),
                root_path: root.to_string_lossy().to_string(),
            }],
        };
        let midx = CatalogMotionIndex::discover_from_config(&cfg);
        assert_eq!(midx.group_indices(MotionSourceKind::SilverPalacePsa).len(), 1);
        assert_eq!(midx.group_indices(MotionSourceKind::EndfieldBin).len(), 1);
        assert_eq!(midx.other_clips.len(), 1);
        assert_eq!(midx.other_clips[0].format_badge, "BVH");

        let sp_match = midx
            .find_matching_group_for_actor("silver_palace_faessy", "Faessy_Default")
            .expect("auto-match Faessy PSA group");
        let clips = CatalogMotionIndex::scan_group_clips(&midx.groups[sp_match]);
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].name, "AN_Faessy_Idle");
        assert_eq!(clips[0].rel_category, "Battle");
    }

    #[test]
    fn catalog_discovers_pmx_and_simulates_optional_real_pmx() {
        let td = tempfile::tempdir().expect("tempdir");
        let pmx_dummy = td.path().join("mmd_hero.pmx");
        std::fs::write(&pmx_dummy, b"PMX ").unwrap();
        let cfg = CatalogConfig {
            version: 1,
            sources: vec![CatalogSourceEntry {
                label: "MMD".into(),
                root_path: td.path().to_string_lossy().to_string(),
            }],
        };
        let idx = CatalogIndex::load_from_config(cfg);
        assert_eq!(idx.items.len(), 1);
        assert_eq!(idx.items[0].format, ModelFormat::Pmx);
        assert_eq!(idx.items[0].format.badge(), "PMX");

        // Auxiliary asset index discovery (e.g. `<root>/fallendoll/catalog/index.json` -> `../export/all/*.glb`)
        let td2 = tempfile::tempdir().expect("tempdir aux");
        let root2 = td2.path();
        std::fs::create_dir_all(root2.join("_unified")).unwrap();
        std::fs::write(root2.join("_unified").join("unified_catalog.json"), r#"{"items":[]}"#).unwrap();
        let fd_cat = root2.join("fallendoll").join("catalog");
        let fd_exp = root2.join("fallendoll").join("export").join("all");
        std::fs::create_dir_all(&fd_cat).unwrap();
        std::fs::create_dir_all(&fd_exp).unwrap();
        std::fs::write(fd_exp.join("Hero.glb"), b"glTF").unwrap();
        let aux_json = json!({
            "version": 1,
            "assets": [
                {
                    "path": "Paralogue/Content/Characters/Alet/Hero",
                    "name": "Hero",
                    "kind": "model",
                    "type": "SkeletalMesh",
                    "file": "../export/all/Hero.glb"
                },
                {
                    "path": "Paralogue/Content/Characters/Missing",
                    "name": "Missing",
                    "kind": "model",
                    "type": "StaticMesh",
                    "file": "../export/all/Missing.glb"
                },
                {
                    "path": "Paralogue/Content/Audio/Click",
                    "name": "Click",
                    "kind": "other",
                    "type": "SoundWave",
                    "file": null
                }
            ]
        });
        std::fs::write(
            fd_cat.join("index.json"),
            serde_json::to_string_pretty(&aux_json).unwrap(),
        )
        .unwrap();
        let idx2 = CatalogIndex::load_from_config(CatalogConfig {
            version: 1,
            sources: vec![CatalogSourceEntry {
                label: "Root".into(),
                root_path: root2.to_string_lossy().to_string(),
            }],
        });
        assert_eq!(idx2.items.len(), 1);
        assert_eq!(idx2.items[0].source_label, "Fallen Doll");
        assert_eq!(idx2.items[0].name, "Hero");
        assert_eq!(idx2.items[0].format, ModelFormat::Glb);

        // Optional live local catalog verification (uses user's untracked catalog_sources.local.json)
        if std::env::var("FORGE_CHECK_LOCAL_CATALOG").ok().as_deref() == Some("1") {
            let t0 = std::time::Instant::now();
            let cfg = CatalogConfig::load_default();
            let live = CatalogIndex::load_from_config(cfg);
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let fd_cnt = live
                .items
                .iter()
                .filter(|it| it.source_label == "Fallen Doll")
                .count();
            let pmx_cnt = live
                .items
                .iter()
                .filter(|it| it.format == ModelFormat::Pmx)
                .count();
            let t1 = std::time::Instant::now();
            let q_hits = live
                .items
                .iter()
                .filter(|it| it.search_blob.contains("alet") || it.search_blob.contains("syringe"))
                .count();
            let filter_ms = t1.elapsed().as_secs_f64() * 1000.0;
            println!(
                "LOCAL_CATALOG_OK total={} fallen_doll={} pmx={} sources={} load_ms={:.1} filter_ms={:.2} query_hits={}",
                live.items.len(),
                fd_cnt,
                pmx_cnt,
                live.source_labels.len(),
                load_ms,
                filter_ms,
                q_hits
            );
            assert!(
                fd_cnt >= 5300,
                "expected >= 5300 Fallen Doll models in live catalog, got {fd_cnt}"
            );
            assert!(
                pmx_cnt >= 175,
                "expected >= 175 PMX models in live catalog, got {pmx_cnt}"
            );
        }

        // Optional local real-PMX visual/physics smoke test (never hardcodes user paths!).
        if let Ok(real_pmx) = std::env::var("FORGE_TEST_PMX") {
            let actor = forge_assets::load_actor_by_id_or_path(&real_pmx)
                .expect("load real PMX via load_actor_by_id_or_path");
            let rig = forge_physics::UniversalRigMap::resolve(&actor);
            assert!(
                rig.is_humanoid(),
                "real PMX must resolve humanoid rig (hips={:?} spine={:?} l_thigh={:?} r_thigh={:?})",
                rig.hips, rig.spine, rig.l_thigh, rig.r_thigh
            );
            let mut doc = forge_core::ForgeDocument::default();
            doc.actor_id = real_pmx.clone();
            doc.timeline.clip = forge_core::MotionClipId::Jogging;
            doc.timeline.motion_enabled = true;
            doc.timeline.paused = false;
            let mut sim = forge_physics::SimulationEngine::new(actor, &doc);
            for _ in 0..15 {
                sim.step(&mut doc, 1.0 / 60.0);
            }
            for sm in &sim.deformed {
                assert!(
                    sm.positions.iter().all(|p| p.is_finite()),
                    "real PMX deformed positions must stay finite"
                );
            }
            let (bmin, bmax) = sim.compute_world_bounds();
            let h = bmax.y - bmin.y;
            assert!(
                h > 1.0 && h < 2.3,
                "real PMX world height should be realistic humanoid meters, got {h:.3}m"
            );
            println!(
                "REAL_PMX_OK name={} verts={} submeshes={} bones={} hair_chains={} height={:.3}m tex_loaded={}",
                sim.actor.name,
                sim.actor.total_vertex_count(),
                sim.actor.submeshes.len(),
                sim.actor.skeleton.bones.len(),
                sim.hair_sim.chain_count(),
                h,
                sim.actor.materials.iter().filter(|m| m.albedo_tex.is_some()).count(),
            );
            if let Ok(out_png) = std::env::var("FORGE_TEST_PMX_OUT") {
                let (device, queue, _adapter, _backend) =
                    forge_render::create_headless_gpu().expect("headless GPU");
                let mut renderer =
                    forge_render::ForgeRenderer::new(&device, &queue, 1280, 768);
                renderer.upload_actor(&device, &queue, &sim.actor);
                let mut cam = forge_render::OrbitCamera::from_state(doc.camera.clone());
                cam.focus_bounds(bmin, bmax);
                let rgba = renderer
                    .render_to_rgba(&device, &queue, &cam, &doc, &sim)
                    .expect("render real PMX");
                let img = image::RgbaImage::from_raw(1280, 768, rgba).expect("rgba image");
                img.save(&out_png).expect("save PMX render PNG");
            }
        }
    }
}
