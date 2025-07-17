import { invoke } from "@tauri-apps/api/core";
import { useState } from "react";
import "./App.css";

interface SearchResult {
  title: string;
  link: string;
  snippet: string;
}

function App() {
  // Web search state
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  // Playwright automation state
  const [pwUrl, setPwUrl] = useState("");
  const [pwAction, setPwAction] = useState("screenshot");
  const [pwResult, setPwResult] = useState("");
  const [pwError, setPwError] = useState("");
  const [pwLoading, setPwLoading] = useState(false);

  // GPT-4 Q&A state
  const [input, setInput] = useState("");
  const [response, setResponse] = useState("");

  const handleGreet = async () => {
    const response = await invoke<string>("greet", { name: "Chamath" });
    alert(response);
  };

  const handleSearch = async () => {
    if (!searchQuery.trim()) return;
    setIsLoading(true);
    try {
      const response = await invoke<string>("search_web", { query: searchQuery });
      const data = JSON.parse(response);
      setSearchResults(data.results || []);
    } catch (error) {
      console.error("Search error:", error);
      alert("Failed to perform search. Make sure the search server is running.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleAsk = async () => {
    if (!input.trim()) return;
    const result = await invoke<string>('ask_gpt_with_memory', { question: input });
    setResponse(prev => prev + `\n\nYou: ${input}\nCasper: ${result}`);
    setInput("");
  };

  const resetMemory = async () => {
    await invoke('reset_memory');
    setResponse("");
  };

  return (
    <div className="app-container">
      <h1>Casper Desktop</h1>
      <div className="search-container">
        <input
          type="text"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          placeholder="Search the web..."
          onKeyPress={(e) => e.key === 'Enter' && handleSearch()}
        />
        <button onClick={handleSearch} disabled={isLoading}>
          {isLoading ? 'Searching...' : 'Search'}
        </button>
      </div>

      <div className="results-container">
        {searchResults.map((result, index) => (
          <div key={index} className="result-item">
            <h3>
              <a href={result.link} target="_blank" rel="noopener noreferrer">
                {result.title}
              </a>
            </h3>
            <p className="result-url">{result.link}</p>
            <p className="result-snippet">{result.snippet}</p>
          </div>
        ))}
      </div>

      {/* --- Playwright Automation Form --- */}
      <div className="playwright-automation-container" style={{ margin: '2rem 0', padding: '1.5rem', background: '#f4f8fa', borderRadius: '8px', maxWidth: 500, marginLeft: 'auto', marginRight: 'auto' }}>
        <h2 style={{ marginBottom: '1rem' }}>Automate Browser Task</h2>
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            setPwResult("");
            setPwError("");
            setPwLoading(true);
            try {
              const task = `Go to ${pwUrl} and ${pwAction === 'screenshot' ? 'take a screenshot' : 'visit the page'}`;
              // @ts-ignore
              const result = await invoke<string>("automate_browser_task_rust", { task });
              setPwResult(result);
            } catch (err: any) {
              setPwError(err?.message || "Automation failed");
            } finally {
              setPwLoading(false);
            }
          }}
          style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}
        >
          <input
            type="url"
            required
            placeholder="Enter URL (e.g. https://example.com)"
            value={pwUrl}
            onChange={e => setPwUrl(e.target.value)}
            style={{ padding: '10px', borderRadius: '4px', border: '1px solid #ccc', fontSize: '16px' }}
          />
          <select
            value={pwAction}
            onChange={e => setPwAction(e.target.value)}
            style={{ padding: '10px', borderRadius: '4px', fontSize: '16px' }}
          >
            <option value="screenshot">Screenshot</option>
            <option value="visit">Visit Only</option>
          </select>
          <button
            type="submit"
            disabled={pwLoading || !pwUrl}
            style={{ padding: '12px 0', background: '#1976d2', color: 'white', border: 'none', borderRadius: '4px', fontSize: '16px', cursor: pwLoading ? 'not-allowed' : 'pointer' }}
          >
            {pwLoading ? 'Running...' : 'Run Task'}
          </button>
        </form>
        {pwResult && (
          <div style={{ marginTop: '1rem', color: '#388e3c', background: '#e8f5e9', padding: '10px', borderRadius: '4px' }}>{pwResult}</div>
        )}
        {pwError && (
          <div style={{ marginTop: '1rem', color: '#d32f2f', background: '#ffebee', padding: '10px', borderRadius: '4px' }}>{pwError}</div>
        )}
      </div>

      <button onClick={handleGreet} className="greet-button">
        Greet Me
      </button>

      <div style={{ padding: "2rem", maxWidth: "600px", margin: "auto", fontFamily: "Arial, sans-serif" }}>
        <h1 style={{ textAlign: "center" }}>Casper – Your AI Assistant</h1>
        <div style={{ display: "flex", marginBottom: "20px" }}>
          <input
            type="text"
            value={input}
            placeholder="Ask me anything..."
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') handleAsk();
            }}
            style={{ flex: 1, padding: "12px", fontSize: "16px" }}
          />
          <button
            onClick={handleAsk}
            style={{
              marginLeft: "10px",
              padding: "12px 20px",
              backgroundColor: "#4CAF50",
              color: "white",
              border: "none",
              borderRadius: "4px",
              cursor: "pointer",
              fontSize: "16px"
            }}
          >
            Ask
          </button>
          <button
            onClick={resetMemory}
            style={{
              marginLeft: "10px",
              padding: "12px 20px",
              backgroundColor: "#f44336",
              color: "white",
              border: "none",
              borderRadius: "4px",
              cursor: "pointer",
              fontSize: "16px"
            }}
          >
            Reset
          </button>
        </div>
        <div style={{ whiteSpace: "pre-wrap", background: "#f9f9f9", padding: "15px", borderRadius: "5px" }}>
          <strong>Conversation:</strong>
          <p>{response.trim()}</p>
        </div>
      </div>
    </div>
  );
}

export default App;