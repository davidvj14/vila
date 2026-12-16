//! The code editor: a `TextEdit` with syntax colours, squiggly underlines
//! under errors and warnings, types and messages on hover, completion of
//! top-level names, and jumping to a position (from the console).

use std::sync::Arc;

use eframe::egui::{self, Color32, Key, Modifiers, Pos2, Rect, Stroke, text::CCursor, text::LayoutJob};

use crate::lang::highlight::{Class, KEYWORDS, classify};
use crate::lang::{EditorInfo, RenderedDiagnostic};

pub const ERROR: Color32 = Color32::from_rgb(240, 110, 100);
pub const WARNING: Color32 = Color32::from_rgb(230, 190, 90);

/// Completion shows at most this many entries at once.
const VISIBLE: usize = 8;

fn color(class: Class, dark: bool) -> Color32 {
    let rgb = |r, g, b| Color32::from_rgb(r, g, b);
    match (class, dark) {
        (Class::Plain, true) => rgb(212, 212, 212),
        (Class::Plain, false) => rgb(40, 40, 40),
        (Class::Keyword, true) => rgb(197, 134, 192),
        (Class::Keyword, false) => rgb(150, 50, 160),
        (Class::Definition, true) => rgb(130, 180, 255),
        (Class::Definition, false) => rgb(20, 90, 200),
        (Class::Upper, true) => rgb(78, 201, 176),
        (Class::Upper, false) => rgb(20, 130, 110),
        (Class::Number, true) => rgb(220, 160, 110),
        (Class::Number, false) => rgb(170, 90, 20),
        (Class::String, true) => rgb(170, 200, 120),
        (Class::String, false) => rgb(60, 130, 30),
        (Class::Comment, true) => rgb(120, 125, 135),
        (Class::Comment, false) => rgb(130, 135, 140),
        (Class::Operator, true) => rgb(160, 190, 220),
        (Class::Operator, false) => rgb(70, 100, 140),
        (Class::Punctuation, true) => rgb(150, 150, 150),
        (Class::Punctuation, false) => rgb(110, 110, 110),
    }
}

fn layout(ui: &egui::Ui, text: &str, wrap_width: f32) -> Arc<egui::Galley> {
    let font_id = egui::TextStyle::Monospace.resolve(ui.style());
    let dark = ui.visuals().dark_mode;
    let mut job = LayoutJob::default();
    for (range, class) in classify(text) {
        let format = egui::TextFormat {
            font_id: font_id.clone(),
            color: color(class, dark),
            italics: class == Class::Comment,
            ..Default::default()
        };
        job.append(&text[range], 0.0, format);
    }
    job.wrap.max_width = wrap_width;
    ui.ctx().fonts_mut(|f| f.layout_job(job))
}

struct Completion {
    /// Char index where the word being completed starts.
    start: usize,
    /// Where the cursor was when the list was made; moving it closes the list.
    cursor: usize,
    items: Vec<(String, String)>,
    selected: usize,
    /// Set by a click in the list; applied on the next frame.
    clicked: Option<usize>,
}

#[derive(Default)]
pub struct Editor {
    completion: Option<Completion>,
    /// A word that was just typed: (start, cursor, word). The list is made
    /// in `decorate`, once the names of the new version are known.
    pending_items: Option<(usize, usize, String)>,
    /// A byte offset to move the cursor to on the next frame.
    jump: Option<usize>,
}

/// What `Editor::show` hands back, for `Editor::decorate`.
pub struct Shown {
    pub output: egui::text_edit::TextEditOutput,
    pub changed: bool,
}

impl Editor {
    pub fn jump_to(&mut self, byte: usize) {
        self.jump = Some(byte);
    }

    fn id(ui: &egui::Ui) -> egui::Id {
        ui.make_persistent_id("code editor")
    }

    /// The text box. Call `decorate` after recompiling, with the same text.
    pub fn show(&mut self, ui: &mut egui::Ui, source: &mut String) -> Shown {
        let id = Self::id(ui);
        let ctx = ui.ctx().clone();
        let focused = ctx.memory(|m| m.has_focus(id));
        let mut changed = false;

        // Keys for the completion list, taken before the text box sees them.
        let mut accept = self.completion.as_mut().and_then(|c| c.clicked.take());
        if let (Some(c), true) = (&mut self.completion, focused) {
            let pressed = |key| ctx.input_mut(|i| i.consume_key(Modifiers::NONE, key));
            if pressed(Key::ArrowDown) {
                c.selected = (c.selected + 1) % c.items.len();
            }
            if pressed(Key::ArrowUp) {
                c.selected = (c.selected + c.items.len() - 1) % c.items.len();
            }
            if pressed(Key::Tab) || pressed(Key::Enter) {
                accept = Some(c.selected);
            }
            if pressed(Key::Escape) {
                self.completion = None;
            }
        }
        if let Some(c) = accept.and_then(|_| self.completion.take()) {
            let k = accept.unwrap_or(0);
            let name = &c.items[k.min(c.items.len() - 1)].0;
            let from = byte_of(source, c.start);
            let to = byte_of(source, c.cursor);
            source.replace_range(from..to, name);
            set_cursor(&ctx, id, c.start + name.chars().count());
            ctx.memory_mut(|m| m.request_focus(id));
            changed = true;
        }

        let jump = self.jump.take().map(|byte| {
            let at = source[..floor_boundary(source, byte)].chars().count();
            set_cursor(&ctx, id, at);
            ctx.memory_mut(|m| m.request_focus(id));
            at
        });

        let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap_width: f32| layout(ui, buf.as_str(), wrap_width);
        let output = egui::TextEdit::multiline(source)
            .id(id)
            .code_editor()
            .frame(egui::Frame::NONE)
            .margin(6)
            .desired_width(f32::INFINITY)
            .min_size(ui.available_size())
            .layouter(&mut layouter)
            .show(ui);
        changed |= output.response.response.changed();
        // What screen readers call it.
        ctx.accesskit_node_builder(id, |b| b.set_label("Program"));

        if let Some(at) = jump {
            let r = output.galley.pos_from_cursor(CCursor::new(at)).translate(output.galley_pos.to_vec2());
            ui.scroll_to_rect(r.expand(20.0), Some(egui::Align::Center));
        }

        let cursor = output.cursor_range.map(|r| r.primary.index.0);
        let has_focus = output.response.response.has_focus();
        if !has_focus {
            self.completion = None;
        } else if output.response.response.changed() {
            self.completion = None;
            if let Some(cursor) = cursor {
                self.start_completion(source, cursor);
            }
        } else if self.completion.as_ref().is_some_and(|c| Some(c.cursor) != cursor) {
            self.completion = None;
        }
        Shown { output, changed }
    }

    fn start_completion(&mut self, text: &str, cursor: usize) {
        let chars: Vec<char> = text.chars().collect();
        let ident = |c: char| c.is_alphanumeric() || c == '_' || c == '\'';
        let mut start = cursor.min(chars.len());
        while start > 0 && ident(chars[start - 1]) {
            start -= 1;
        }
        let word: String = chars[start..cursor.min(chars.len())].iter().collect();
        // Only after typing a name: not in numbers, and not right after a `.`
        // (a field), where top-level names don't belong.
        let after_dot = start > 0 && chars[start - 1] == '.';
        if word.is_empty() || !word.starts_with(|c: char| c.is_alphabetic()) || after_dot {
            return;
        }
        let in_comment_or_string = {
            let byte = byte_of(text, start);
            classify(text)
                .iter()
                .any(|(r, c)| r.contains(&byte) && matches!(c, Class::Comment | Class::String))
        };
        if in_comment_or_string {
            return;
        }
        self.pending_items = Some((start, cursor, word));
    }

    /// Underlines, hover text and the completion list. Call after the
    /// program was recompiled for the current text.
    pub fn decorate(
        &mut self,
        ui: &egui::Ui,
        shown: &Shown,
        text: &str,
        diagnostics: &[RenderedDiagnostic],
        info: &EditorInfo,
    ) {
        if let Some((start, cursor, word)) = self.pending_items.take() {
            let mut items: Vec<(String, String)> = info
                .names
                .iter()
                .filter(|(n, _)| n.starts_with(&word) && *n != word)
                .cloned()
                .chain(
                    KEYWORDS
                        .iter()
                        .filter(|k| k.starts_with(&word) && **k != word)
                        .map(|k| (k.to_string(), "keyword".to_string())),
                )
                .collect();
            items.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then(a.0.cmp(&b.0)));
            items.dedup_by(|a, b| a.0 == b.0);
            if !items.is_empty() {
                self.completion = Some(Completion { start, cursor, items, selected: 0, clicked: None });
            }
        }

        let output = &shown.output;
        let hovered_diag = mark_diagnostics(ui, output, text, diagnostics);
        if !hovered_diag && self.completion.is_none() {
            show_type_on_hover(output, text, info);
        }
        self.show_completion(ui, output);
    }

    fn show_completion(&mut self, ui: &egui::Ui, output: &egui::text_edit::TextEditOutput) {
        let Some(c) = &mut self.completion else { return };
        let anchor = output.galley.pos_from_cursor(CCursor::new(c.start)).translate(output.galley_pos.to_vec2());
        let first = c.selected.saturating_sub(VISIBLE - 1);
        egui::Area::new(Self::id(ui).with("completion"))
            .order(egui::Order::Foreground)
            .fixed_pos(anchor.left_bottom() + egui::vec2(0.0, 2.0))
            .show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_max_width(460.0);
                    for (i, (name, ty)) in c.items.iter().enumerate().skip(first).take(VISIBLE) {
                        let text = egui::text::LayoutJob::single_section(name.clone(), egui::TextFormat {
                            font_id: egui::TextStyle::Monospace.resolve(ui.style()),
                            color: ui.visuals().strong_text_color(),
                            ..Default::default()
                        });
                        let row = ui.horizontal(|ui| {
                            let r = ui.selectable_label(i == c.selected, text);
                            ui.label(egui::RichText::new(ty).monospace().weak());
                            r
                        });
                        if row.inner.clicked() {
                            c.clicked = Some(i);
                        }
                    }
                    if c.items.len() > VISIBLE {
                        ui.label(egui::RichText::new(format!("{} more · ↑↓ to move, Tab to accept", c.items.len() - VISIBLE)).small().weak());
                    }
                });
            });
    }
}

fn set_cursor(ctx: &egui::Context, id: egui::Id, char_index: usize) {
    let mut state = egui::text_edit::TextEditState::load(ctx, id).unwrap_or_default();
    state.cursor.set_char_range(Some(egui::text::CCursorRange::one(CCursor::new(char_index))));
    state.store(ctx, id);
}

fn floor_boundary(text: &str, mut i: usize) -> usize {
    i = i.min(text.len());
    while !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Byte offset of a char index.
fn byte_of(text: &str, char_index: usize) -> usize {
    text.char_indices().nth(char_index).map_or(text.len(), |(b, _)| b)
}

/// Underline every diagnostic that points into `text`, and show the message
/// of the one under the mouse. Returns whether one was hovered.
fn mark_diagnostics(ui: &egui::Ui, output: &egui::text_edit::TextEditOutput, text: &str, diagnostics: &[RenderedDiagnostic]) -> bool {
    let galley = &output.galley;
    let origin = output.galley_pos.to_vec2();
    let painter = ui.painter();
    let hover = output.response.response.hover_pos();
    let mut hovered: Vec<&RenderedDiagnostic> = Vec::new();

    // Warnings first, so errors are drawn on top where they overlap.
    let mut ordered: Vec<&RenderedDiagnostic> = diagnostics.iter().collect();
    ordered.sort_by_key(|d| !d.warning);
    for d in ordered {
        let Some((start, mut end)) = d.user_span() else { continue };
        if d.warning {
            // A missing-case warning spans the whole `case` or function:
            // marking its first line is enough.
            let first_line_end = text.get(start..).and_then(|t| t.find('\n')).map_or(text.len(), |n| start + n);
            if first_line_end > start {
                end = end.min(first_line_end);
            }
        }
        let Some(chars) = char_range(text, start, end) else { continue };
        let colour = if d.warning { WARNING } else { ERROR };
        for row in row_rects(galley, text, chars) {
            let row = row.translate(origin);
            squiggle(painter, row, colour);
            if hover.is_some_and(|p| row.expand2(egui::vec2(1.0, 2.0)).contains(p)) && !hovered.iter().any(|h| std::ptr::eq(*h, d)) {
                hovered.push(d);
            }
        }
    }

    if hovered.is_empty() {
        return false;
    }
    // Errors before warnings in the tooltip.
    hovered.sort_by_key(|d| d.warning);
    egui::Tooltip::for_enabled(&output.response.response).at_pointer().gap(12.0).show(|ui| {
        ui.set_max_width(520.0);
        for d in hovered {
            let (colour, kind) = match (d.warning, d.runtime) {
                (true, _) => (WARNING, "warning"),
                (false, true) => (ERROR, "runtime error"),
                (false, false) => (ERROR, "error"),
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new(format!("{kind}:")).monospace().color(colour));
                ui.label(egui::RichText::new(&d.message).monospace());
            });
        }
    });
    true
}

/// `name :: type` for the name under the mouse.
fn show_type_on_hover(output: &egui::text_edit::TextEditOutput, text: &str, info: &EditorInfo) {
    let Some(p) = output.response.response.hover_pos() else { return };
    let origin = output.galley_pos.to_vec2();
    let index = output.galley.cursor_from_pos(p - origin.to_pos2()).index.0;
    // The cursor position nearest the pointer may be just after the name.
    let candidates = [index, index.saturating_sub(1)];
    for i in candidates {
        let byte = byte_of(text, i);
        let Some((start, end, label)) = info
            .hovers
            .iter()
            .filter(|(s, e, _)| *s <= byte && byte < *e)
            .min_by_key(|(s, e, _)| e - s)
        else {
            continue;
        };
        if *end > text.len() || !text.is_char_boundary(*start) || !text.is_char_boundary(*end) {
            return;
        }
        let Some(chars) = char_range(text, *start, *end) else { return };
        let over = row_rects(&output.galley, text, chars)
            .iter()
            .any(|r| r.translate(origin).expand2(egui::vec2(0.5, 1.0)).contains(p));
        if over {
            egui::Tooltip::for_enabled(&output.response.response).at_pointer().gap(12.0).show(|ui| {
                ui.set_max_width(520.0);
                ui.label(egui::RichText::new(label).monospace());
            });
            return;
        }
    }
}

/// The span as char indices (what the galley counts in), never empty and
/// never just a line break: an error at the end of a line (like "the line
/// ended") marks the last character before it.
fn char_range(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let (mut start, mut end) = (floor_boundary(text, start), floor_boundary(text, end));
    if end < start {
        end = start;
    }
    if text[start..end].trim().is_empty() {
        let before = text[..start].trim_end();
        if before.is_empty() {
            // Nothing before: mark the first character there is.
            let first = text.len() - text.trim_start().len();
            let c = text[first..].chars().next()?;
            (start, end) = (first, first + c.len_utf8());
        } else {
            let c = before.chars().next_back()?;
            (start, end) = (before.len() - c.len_utf8(), before.len());
        }
    }
    let s = text[..start].chars().count();
    Some((s, s + text[start..end].chars().count()))
}

/// One rectangle per visual row the char range covers, skipping leading
/// indentation and line breaks.
fn row_rects(galley: &egui::Galley, text: &str, (start, end): (usize, usize)) -> Vec<Rect> {
    let chars: Vec<char> = text.chars().skip(start).take(end - start).collect();
    let mut rects: Vec<Rect> = Vec::new();
    let mut at_line_start = start == 0 || text.chars().nth(start - 1) == Some('\n');
    for (k, ch) in chars.iter().enumerate() {
        if *ch == '\n' {
            at_line_start = true;
            continue;
        }
        if at_line_start && ch.is_whitespace() {
            continue;
        }
        at_line_start = false;
        let i = start + k;
        let left = galley.pos_from_cursor(CCursor::new(i));
        let right = galley.pos_from_cursor(CCursor::new(i + 1));
        let x1 = if (right.min.y - left.min.y).abs() < 0.5 { right.min.x } else { left.min.x + 7.0 };
        let r = Rect::from_min_max(Pos2::new(left.min.x, left.min.y), Pos2::new(x1, left.max.y));
        match rects.last_mut() {
            Some(last) if (last.min.y - r.min.y).abs() < 0.5 => *last = last.union(r),
            _ => rects.push(r),
        }
    }
    rects
}

fn squiggle(painter: &egui::Painter, row: Rect, colour: Color32) {
    let y = row.max.y - 1.0;
    let (step, amp) = (2.5, 1.2);
    let mut points = Vec::new();
    let mut x = row.min.x;
    let mut up = true;
    while x <= row.max.x {
        points.push(Pos2::new(x, if up { y - amp } else { y + amp }));
        up = !up;
        x += step;
    }
    if points.len() < 2 {
        points = vec![Pos2::new(row.min.x, y), Pos2::new(row.max.x.max(row.min.x + 4.0), y)];
    }
    painter.add(egui::Shape::line(points, Stroke::new(1.2, colour)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    struct State {
        editor: Editor,
        source: String,
        info: EditorInfo,
        diags: Vec<RenderedDiagnostic>,
        /// Where the text was drawn last frame, to aim the mouse.
        galley: Option<(Arc<egui::Galley>, Pos2)>,
    }

    impl State {
        fn new(source: &str) -> Self {
            let mut s = State { editor: Editor::default(), source: source.into(), info: EditorInfo::default(), diags: Vec::new(), galley: None };
            s.recompile();
            s
        }
        fn recompile(&mut self) {
            let (result, info) = crate::lang::compile_with_info(&self.source, None);
            self.info = info;
            self.diags = match result {
                Ok(p) => p.warnings,
                Err(d) => d,
            };
        }
    }

    fn harness(source: &str) -> Harness<'static, State> {
        let mut h = Harness::builder().with_size(egui::vec2(700.0, 400.0)).build_ui_state(
            |ui, s: &mut State| {
                let shown = s.editor.show(ui, &mut s.source);
                if shown.changed {
                    s.recompile();
                }
                s.editor.decorate(ui, &shown, &s.source, &s.diags, &s.info);
                s.galley = Some((shown.output.galley.clone(), shown.output.galley_pos));
            },
            State::new(source),
        );
        h.run();
        h
    }

    /// Put the cursor at the end of the text, with the editor focused.
    fn cursor_to_end(h: &mut Harness<'static, State>) {
        let end = h.state().source.len();
        h.state_mut().editor.jump_to(end);
        h.run();
    }

    #[test]
    fn completion_offers_names_and_tab_accepts() {
        let mut h = harness("scene frame = []\nx = ");
        cursor_to_end(&mut h);
        h.event(egui::Event::Text("norm".into()));
        h.run();
        let c = h.state().editor.completion.as_ref().expect("a completion list");
        assert_eq!(c.items[0].0, "normalize");
        assert_eq!(c.items[0].1, "Vec3 -> Vec3");
        h.get_by_label("normalize"); // it's on screen
        h.key_press(Key::Tab);
        h.run();
        assert_eq!(h.state().source, "scene frame = []\nx = normalize");
        assert!(h.state().editor.completion.is_none());

        // Typing on continues from the new cursor position.
        h.event(egui::Event::Text(" (vec3 1 2 3)".into()));
        h.run();
        assert_eq!(h.state().source, "scene frame = []\nx = normalize (vec3 1 2 3)");
        assert!(h.state().diags.is_empty(), "{:?}", h.state().diags);
    }

    #[test]
    fn completion_moves_with_arrows_and_escape_closes() {
        let mut h = harness("scene frame = []\nx = ");
        cursor_to_end(&mut h);
        h.event(egui::Event::Text("ro".into()));
        h.run();
        let items: Vec<String> = h.state().editor.completion.as_ref().unwrap().items.iter().map(|i| i.0.clone()).collect();
        assert!(items.contains(&"rotateX".to_string()), "{items:?}");
        h.key_press(Key::ArrowDown);
        h.run();
        assert_eq!(h.state().editor.completion.as_ref().unwrap().selected, 1);
        h.key_press(Key::Escape);
        h.run();
        assert!(h.state().editor.completion.is_none());
        assert_eq!(h.state().source, "scene frame = []\nx = ro");
    }

    #[test]
    fn no_completion_in_comments_or_after_a_dot() {
        let mut h = harness("scene frame = []\n-- ");
        cursor_to_end(&mut h);
        h.event(egui::Event::Text("norm".into()));
        h.run();
        assert!(h.state().editor.completion.is_none());

        let mut h = harness("scene frame = []\nt f = f.");
        cursor_to_end(&mut h);
        h.event(egui::Event::Text("ti".into()));
        h.run();
        assert!(h.state().editor.completion.is_none());
    }

    #[test]
    fn hovering_a_name_shows_its_type() {
        let src = "scene frame = []\ntwice f x = f (f x)\n";
        let mut h = harness(src);
        let (galley, pos) = h.state().galley.clone().unwrap();
        let at = src.find("twice").unwrap() + 2;
        let r = galley.pos_from_cursor(CCursor::new(at)).translate(pos.to_vec2());
        h.hover_at(r.center());
        h.run();
        h.get_by_label("twice :: (a -> a) -> a -> a");
    }

    #[test]
    fn hovering_an_error_shows_the_message() {
        let src = "scene frame = []\nbad = vec3 1 \"two\" 3\n";
        let mut h = harness(src);
        let (galley, pos) = h.state().galley.clone().unwrap();
        let at = src.find("two").unwrap();
        let r = galley.pos_from_cursor(CCursor::new(at)).translate(pos.to_vec2());
        h.hover_at(r.center());
        h.run();
        h.get_by_label_contains("expected `F32`, found `String`");
    }

    #[test]
    fn jump_moves_the_cursor() {
        let src = "scene frame = []\nabc = 1\n";
        let mut h = harness(src);
        let at = src.find("abc").unwrap();
        h.state_mut().editor.jump_to(at);
        h.run();
        // Typing now lands at the jump target.
        h.event(egui::Event::Text("z".into()));
        h.run();
        assert_eq!(h.state().source, "scene frame = []\nzabc = 1\n");
    }
}
