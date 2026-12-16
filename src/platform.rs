//! What differs between the desktop app and the web demo: the clock, files,
//! dialogs and saving.
//!
//! On the web there's no file system. The examples, their shaders and images
//! are built into the program (`FILES`), programs are opened with the
//! browser's file picker, and saving or exporting downloads a file.

use std::path::{Path, PathBuf};
#[cfg(target_arch = "wasm32")]
use std::path::Component;

/// `std::time::Instant` on the desktop; the browser's clock on the web, where
/// std's panics.
pub use web_time::{Instant, SystemTime};

/// Where the examples are: the folder on the desktop, the built-in copies on
/// the web.
#[cfg(not(target_arch = "wasm32"))]
pub const EXAMPLES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples");
#[cfg(target_arch = "wasm32")]
pub const EXAMPLES_DIR: &str = "examples";

// ---- files -------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    std::fs::read(path)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn exists(path: &Path) -> bool {
    path.exists()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok().map(SystemTime::from)
}

/// The example programs (`.vl`), sorted.
#[cfg(not(target_arch = "wasm32"))]
pub fn examples() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(EXAMPLES_DIR)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "vl"))
        .collect();
    files.sort();
    files
}

/// Everything the examples read, built into the web demo.
#[cfg(target_arch = "wasm32")]
const FILES: &[(&str, &[u8])] = &[
    ("examples/bracket.vl", include_bytes!("../examples/bracket.vl")),
    ("examples/classes.vl", include_bytes!("../examples/classes.vl")),
    ("examples/cube.vl", include_bytes!("../examples/cube.vl")),
    ("examples/instances.vl", include_bytes!("../examples/instances.vl")),
    ("examples/knob.vl", include_bytes!("../examples/knob.vl")),
    ("examples/lit.vl", include_bytes!("../examples/lit.vl")),
    ("examples/screens.vl", include_bytes!("../examples/screens.vl")),
    ("examples/shaders/instanced.wgsl", include_bytes!("../examples/shaders/instanced.wgsl")),
    ("examples/shaders/lit.wgsl", include_bytes!("../examples/shaders/lit.wgsl")),
    ("assets/diamond.png", include_bytes!("../assets/diamond.png")),
];

/// `examples/shaders/../x.wgsl` as `examples/x.wgsl`, the way `FILES` names it.
#[cfg(target_arch = "wasm32")]
fn normalize(path: &Path) -> String {
    let mut parts: Vec<String> = Vec::new();
    for c in path.components() {
        match c {
            Component::Normal(p) => parts.push(p.to_string_lossy().into_owned()),
            Component::ParentDir => {
                parts.pop();
            }
            _ => {}
        }
    }
    parts.join("/")
}

#[cfg(target_arch = "wasm32")]
fn built_in(path: &Path) -> Option<&'static [u8]> {
    let name = normalize(path);
    FILES.iter().find(|(n, _)| *n == name).map(|(_, bytes)| *bytes)
}

#[cfg(target_arch = "wasm32")]
pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    built_in(path).map(<[u8]>::to_vec).ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::NotFound, "the web demo only has the examples' files")
    })
}

#[cfg(target_arch = "wasm32")]
pub fn exists(path: &Path) -> bool {
    built_in(path).is_some()
}

/// Built-in files never change.
#[cfg(target_arch = "wasm32")]
pub fn modified(_path: &Path) -> Option<SystemTime> {
    None
}

#[cfg(target_arch = "wasm32")]
pub fn examples() -> Vec<PathBuf> {
    FILES.iter().filter(|(n, _)| n.ends_with(".vl")).map(|(n, _)| PathBuf::from(n)).collect()
}

pub fn read_to_string(path: &Path) -> std::io::Result<String> {
    String::from_utf8(read(path)?).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

// ---- dialogs -----------------------------------------------------------------

/// Ask a yes/no question.
pub fn confirm(title: &str, question: &str) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        rfd::MessageDialog::new()
            .set_title(title)
            .set_description(question)
            .set_buttons(rfd::MessageButtons::YesNo)
            .show()
            == rfd::MessageDialogResult::Yes
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = title;
        web_sys::window().and_then(|w| w.confirm_with_message(question).ok()).unwrap_or(true)
    }
}

/// Save `bytes`: a save dialog on the desktop (None if cancelled), a download
/// on the web. Returns where it went, for the notice.
pub fn save(name: &str, filter: (&str, &[&str]), dir: Option<&Path>, bytes: &[u8]) -> Option<Result<String, String>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut dialog = rfd::FileDialog::new().add_filter(filter.0, filter.1).set_file_name(name);
        if let Some(dir) = dir {
            dialog = dialog.set_directory(dir);
        }
        let out = dialog.save_file()?;
        Some(std::fs::write(&out, bytes).map(|()| out.display().to_string()).map_err(|e| format!("{}: {e}", out.display())))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (filter, dir);
        Some(download(name, bytes).map(|()| format!("{name} (downloaded)")))
    }
}

/// Hand the browser a file to download.
#[cfg(target_arch = "wasm32")]
fn download(name: &str, bytes: &[u8]) -> Result<(), String> {
    use wasm_bindgen::JsCast;
    let fail = |e: wasm_bindgen::JsValue| format!("couldn't download {name}: {e:?}");
    let array = js_sys_array(bytes);
    let options = web_sys::BlobPropertyBag::new();
    options.set_type("application/octet-stream");
    let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&array, &options).map_err(fail)?;
    let url = web_sys::Url::create_object_url_with_blob(&blob).map_err(fail)?;
    let document = web_sys::window().and_then(|w| w.document()).ok_or("no document")?;
    let a: web_sys::HtmlAnchorElement = document.create_element("a").map_err(fail)?.dyn_into().map_err(|_| "no anchor")?;
    a.set_href(&url);
    a.set_download(name);
    a.click();
    web_sys::Url::revoke_object_url(&url).map_err(fail)?;
    Ok(())
}

/// A JS array holding one `Uint8Array` with a copy of the bytes (what `Blob` takes).
#[cfg(target_arch = "wasm32")]
fn js_sys_array(bytes: &[u8]) -> wasm_bindgen::JsValue {
    let data = wasm_bindgen::JsValue::from(web_sys::js_sys::Uint8Array::from(bytes));
    web_sys::js_sys::Array::of1(&data).into()
}

/// A program opened with the browser's file picker: it arrives later, so the
/// app checks this every frame.
#[cfg(target_arch = "wasm32")]
pub type Picked = std::rc::Rc<std::cell::RefCell<Option<(String, String)>>>;

/// Show the browser's file picker; the chosen file's name and text land in
/// `into`.
#[cfg(target_arch = "wasm32")]
pub fn pick_program(into: &Picked) {
    let into = into.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let Some(file) = rfd::AsyncFileDialog::new().add_filter("program", &["vl"]).pick_file().await else { return };
        let bytes = file.read().await;
        *into.borrow_mut() = Some((file.file_name(), String::from_utf8_lossy(&bytes).into_owned()));
    });
}

// ---- the web page ----------------------------------------------------------------

/// The program being edited is kept in the browser between visits.
#[cfg(target_arch = "wasm32")]
const STORED: &str = "tesis-v2.program";

#[cfg(target_arch = "wasm32")]
fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

/// The program left in the editor last time, with its name.
#[cfg(target_arch = "wasm32")]
pub fn stored_program() -> Option<(Option<String>, String)> {
    let s = storage()?;
    let source = s.get_item(STORED).ok()??;
    let name = s.get_item(&format!("{STORED}.name")).ok().flatten();
    Some((name, source))
}

#[cfg(target_arch = "wasm32")]
pub fn store_program(name: Option<&str>, source: &str) {
    if let Some(s) = storage() {
        let _ = s.set_item(STORED, source);
        match name {
            Some(n) => {
                let _ = s.set_item(&format!("{STORED}.name"), n);
            }
            None => {
                let _ = s.remove_item(&format!("{STORED}.name"));
            }
        }
    }
}

/// `?example=knob` in the page's address: the example to open.
#[cfg(target_arch = "wasm32")]
pub fn requested_example() -> Option<PathBuf> {
    let search = web_sys::window()?.location().search().ok()?;
    let name = web_sys::UrlSearchParams::new_with_str(&search).ok()?.get("example")?;
    let path = PathBuf::from(format!("{EXAMPLES_DIR}/{name}.vl"));
    exists(&path).then_some(path)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    #[test]
    fn every_example_file_is_built_into_the_web_demo() {
        // The web list is written by hand; it must not miss a file.
        let src = include_str!("platform.rs");
        let mut missing = Vec::new();
        for dir in ["examples", "examples/shaders", "assets"] {
            let full = concat!(env!("CARGO_MANIFEST_DIR"), "/").to_string() + dir;
            for entry in std::fs::read_dir(full).unwrap().flatten() {
                if entry.path().is_file() {
                    let name = format!("(\"{dir}/{}\"", entry.file_name().to_string_lossy());
                    if !src.contains(&name) {
                        missing.push(name);
                    }
                }
            }
        }
        assert!(missing.is_empty(), "add these to FILES: {missing:?}");
    }
}
