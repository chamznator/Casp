#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::env;
use dotenvy::dotenv;
use serde::{Deserialize, Serialize};
use tauri::command;
use once_cell::sync::Lazy;
use std::sync::Mutex;
use reqwest;

#[derive(Serialize, Deserialize, Clone)]
struct Message {
    role: String,   // "user" or "assistant"
    content: String,
}

static CONVERSATION_HISTORY: Lazy<Mutex<Vec<Message>>> = Lazy::new(|| Mutex::new(Vec::new()));

#[command]
fn greet(name: &str) -> String {
    format!("Hey {}, I'm Casper ", name)
}

#[command]
async fn ask_gpt_with_memory(question: String) -> Result<String, String> {
    dotenv().ok();
    let api_key = env::var("OPENAI_API_KEY").map_err(|e| e.to_string())?;
    let client = reqwest::Client::new();

    let system_prompt = "You are Casper, a smart, friendly, and concise virtual assistant. \
You help with tasks, questions, and information in a professional and personable tone. \
You are the right hand man and the best friend.";

    // Clone history and prepend system prompt
    let mut history_snapshot = {
        let history = CONVERSATION_HISTORY.lock().unwrap();
        history.clone()
    };

    // Insert system prompt once at the beginning
    if history_snapshot.is_empty() {
        history_snapshot.push(Message { role: "system".into(), content: system_prompt.into() });
    }

    history_snapshot.push(Message { role: "user".into(), content: question.clone() });

    let body = serde_json::json!({
        "model": "gpt-4",
        "messages": history_snapshot,
        "temperature": 0.7
    });

    let res = client
        .post("https://api.openai.com/v1/chat/completions")
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;

    let json: serde_json::Value = res.json().await.map_err(|e| e.to_string())?;
    let reply = json["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();

    // Append to conversation history
    {
        let mut history = CONVERSATION_HISTORY.lock().unwrap();
        if history.is_empty() {
            history.push(Message { role: "system".into(), content: system_prompt.into() });
        }
        history.push(Message { role: "user".into(), content: question });
        history.push(Message { role: "assistant".into(), content: reply.clone() });
    }

    Ok(reply)
}

#[tauri::command]
fn reset_memory() {
    let mut history = CONVERSATION_HISTORY.lock().unwrap();
    history.clear();
}

#[tokio::main]
async fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            greet,
            ask_gpt_with_memory,
            reset_memory
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri app");
}
