import sys
import os
from dotenv import load_dotenv

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()

def test_imports():
    """Test if all required imports are working."""
    try:
        from autogen.agentchat import AssistantAgent, UserProxyAgent, GroupChat
        from autogen.agentchat.conversable_agent import AgentMessage
        print("✅ All imports successful!")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

if __name__ == "__main__":
    print("Testing AutoGen imports...")
    if test_imports():
        print("\nYou can now run the AutoGen agents with:")
        print("python -m agents.autogen_core.run_autogen")
    else:
        print("\n❌ There was an error with the imports. Please check your installation.")
