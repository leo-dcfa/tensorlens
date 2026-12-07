//! The checkpoint's chat template, rendered with minijinja.
//!
//! `chat_template.jinja` is written for Hugging Face's Jinja with Python's string methods and the
//! `tojson`/`dictsort` filters. The template also wraps assistant turns in `{% generation %}` blocks,
//! which only mark a training mask; those tags are removed before rendering. The template does not open
//! the assistant turn itself, so [`ChatRenderer::render`] appends the model turn opener
//! (`<|message_model|>`) after it, as the reference renderer does for `add_generation_prompt`.

use std::path::Path;

use anyhow::{bail, Context, Result};
use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::json;
use tl_api::ChatMessage;

/// The token that opens an assistant turn.
pub const MODEL_TURN_OPENER: &str = "<|message_model|>";

/// A loaded chat template.
pub struct ChatRenderer {
    env: Environment<'static>,
    template: String,
    source: String,
}

impl std::fmt::Debug for ChatRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatRenderer")
            .field("template", &self.template)
            .finish()
    }
}

impl ChatRenderer {
    /// Load `chat_template.jinja` from a checkpoint directory.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self> {
        let path = directory.as_ref().join("chat_template.jinja");
        let source = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        let source = strip_generation_tags(&source);
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", json_filter);
        env.add_filter("dictsort", dictsort_filter);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned("chat", source.clone())
            .context("parsing chat_template.jinja")?;
        Ok(Self {
            env,
            template: "chat".to_string(),
            source,
        })
    }

    /// The template source actually rendered (after removing the training-mask tags).
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The thinking-effort levels the template names, weakest first, if it takes `reasoning_effort`.
    ///
    /// Read from the template's own `effort_map`, so the engine offers exactly what the model was given.
    pub fn effort_levels(&self) -> Vec<String> {
        let Some(start) = self.source.find("effort_map = {") else {
            return Vec::new();
        };
        let body = &self.source[start + "effort_map = {".len()..];
        let Some(end) = body.find('}') else {
            return Vec::new();
        };
        body[..end]
            .split(',')
            .filter_map(|pair| pair.split(':').next())
            .map(|name| name.trim().trim_matches('"').to_string())
            .filter(|name| !name.is_empty())
            .collect()
    }

    /// Render `messages` and open the assistant turn.
    pub fn render(&self, messages: &[ChatMessage]) -> Result<String> {
        self.render_with(messages, None)
    }

    /// [`ChatRenderer::render`] with a thinking effort: one of [`ChatRenderer::effort_levels`] or a number
    /// the template accepts. `None` leaves the template's own default.
    pub fn render_with(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<&serde_json::Value>,
    ) -> Result<String> {
        if messages.is_empty() {
            bail!("a chat request needs at least one message");
        }
        let messages: Vec<Value> = messages
            .iter()
            .map(|message| {
                if !matches!(
                    message.role.as_str(),
                    "system" | "user" | "assistant" | "tool" | "developer"
                ) {
                    return Err(anyhow::anyhow!("unknown message role {:?}", message.role));
                }
                Ok(minijinja::value::Value::from_serialize(json!({
                    "role": message.role,
                    "content": message.content,
                })))
            })
            .collect::<Result<Vec<_>>>()?;
        let template = self
            .env
            .get_template(&self.template)
            .context("the chat template was not loaded")?;
        let mut rendered = template
            .render(minijinja::context! {
                messages => messages,
                add_generation_prompt => true,
                reasoning_effort => reasoning_effort.map(Value::from_serialize),
            })
            .map_err(|error| anyhow::anyhow!("{error:#}"))
            .context("rendering the chat template")?;
        rendered.push_str(MODEL_TURN_OPENER);
        Ok(rendered)
    }
}

/// Drop `{% generation %}` / `{% endgeneration %}` tag blocks; they only mark a training mask.
fn strip_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        match rest[start..].find("%}") {
            Some(offset) => {
                let end = start + offset + 2;
                let inner = rest[start + 2..end - 2].trim().trim_matches('-').trim();
                out.push_str(&rest[..start]);
                if inner != "generation" && inner != "endgeneration" {
                    out.push_str(&rest[start..end]);
                }
                rest = &rest[end..];
            }
            None => break,
        }
    }
    out.push_str(rest);
    out
}

/// Python's `tojson`, with the keyword arguments the template passes accepted and ignored in effect.
///
/// `serde_json`'s maps are sorted and its output is compact, which is exactly what
/// `tojson(sort_keys=true, separators=(",", ":"))` asks for.
fn json_filter(value: Value, kwargs: Kwargs) -> std::result::Result<Value, Error> {
    let _: Option<bool> = kwargs.get("sort_keys").ok();
    let _: Option<String> = kwargs.get("separators").ok();
    kwargs.assert_all_used()?;
    let json = serde_json::to_string(&value).map_err(|error| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("tojson could not serialise the value: {error}"),
        )
    })?;
    Ok(Value::from_safe_string(json))
}

/// Python's `dictsort`: a sequence of `[key, value]` pairs, sorted by key.
fn dictsort_filter(value: Value, kwargs: Kwargs) -> std::result::Result<Value, Error> {
    let _: Option<bool> = kwargs.get("case_sensitive").ok();
    kwargs.assert_all_used()?;
    let mut pairs: Vec<(String, Value)> = Vec::new();
    for key in value
        .try_iter()
        .map_err(|_| Error::new(ErrorKind::InvalidOperation, "dictsort needs a mapping"))?
    {
        let item = value
            .get_item(&key)
            .map_err(|_| Error::new(ErrorKind::InvalidOperation, "dictsort needs a mapping"))?;
        pairs.push((key.to_string(), item));
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let out: Vec<Value> = pairs
        .into_iter()
        .map(|(key, item)| Value::from(vec![Value::from(key), item]))
        .collect();
    Ok(Value::from(out))
}

/// The template's `raise_exception`, surfaced as a render error.
fn raise_exception(message: String) -> std::result::Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_tags_are_removed() {
        let source = "a{%- generation -%}b{%- endgeneration -%}c{% if x %}d{% endif %}";
        assert_eq!(strip_generation_tags(source), "abc{% if x %}d{% endif %}");
    }

    #[test]
    fn tojson_is_compact_and_sorted() {
        let value = Value::from_serialize(json!({"b": 1, "a": [1, 2]}));
        let kwargs: Kwargs = [
            ("sort_keys", Value::from(true)),
            ("separators", Value::from(":,")),
        ]
        .into_iter()
        .collect();
        let json = json_filter(value, kwargs).unwrap();
        assert_eq!(json.to_string(), r#"{"a":[1,2],"b":1}"#);
    }

    #[test]
    fn dictsort_sorts_by_key() {
        let value = Value::from_serialize(json!({"b": 2, "a": 1}));
        let kwargs: Kwargs = Vec::<(&str, Value)>::new().into_iter().collect();
        let out = dictsort_filter(value, kwargs).unwrap().to_string();
        assert_eq!(out, r#"[["a", 1], ["b", 2]]"#);
    }

    #[test]
    fn raise_exception_is_an_error() {
        assert!(raise_exception("nope".to_string()).is_err());
    }
}
