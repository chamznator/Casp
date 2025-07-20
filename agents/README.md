# Casper - AutoGen Web Agent

Casper is an autonomous web agent powered by AutoGen that can browse the web, interact with websites, and answer questions based on web content.

## Features

- **Web Browsing**: Automatically navigates websites to find information
- **Multimodal Support**: Can understand both text and visual content
- **Interactive**: Chat-based interface for natural interaction
- **Extensible**: Built on AutoGen's flexible agent framework

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r ../requirements.txt
   
   # Install Playwright browsers
   playwright install
   ```

2. **Environment Variables**:
   Create a `.env` file in the project root with your OpenAI API key:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Usage

Run the Casper agent with:

```bash
python -m agents.casper_agent
```

Once running, you can ask questions like:
- "What's the weather in New York?"
- "Find me the latest news about AI"
- "What are the top-rated restaurants in San Francisco?"

Type 'exit' to quit the application.

## Configuration

You can modify the following settings in `casper_agent.py`:
- `MODEL`: Change the OpenAI model (default: "gpt-4o-mini")
- `headless`: Set to `True` to run the browser in headless mode
- `animate_actions`: Set to `False` to disable browser animations

## Dependencies

- Python 3.8+
- AutoGen AgentChat
- Playwright for browser automation
- OpenAI API key
