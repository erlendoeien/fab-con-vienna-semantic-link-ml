"""
Authentication utilities for Azure AD / Entra ID integration.
Handles token acquisition and management for GraphQL API access.
"""

import os

from azure.identity import InteractiveBrowserCredential
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Azure AD / Entra ID Configuration
CLIENT_ID = os.getenv("CLIENT_ID")
CLIENT_SECRET = os.getenv("CLIENT_SECRET")
TENANT_ID = os.getenv("TENANT_ID")
AUTHORITY = f"https://login.microsoftonline.com/{TENANT_ID}"
SCOPE = [os.getenv("API_SCOPE")]


def get_access_token():
    """Get an access token for the GraphQL API.
    
    Returns None if the required dependencies are not available or authentication fails.
    
    Note: This is for development purposes only. For production, always register 
    an application in a Microsoft Entra ID tenant and use the appropriate client_id and scopes.
    See: https://learn.microsoft.com/en-us/fabric/data-engineering/connect-apps-api-graphql#create-a-microsoft-entra-app
    """
    try:
        app = InteractiveBrowserCredential()
        scp = 'https://analysis.windows.net/powerbi/api/user_impersonation'
        result = app.get_token(scp)
        
        if not result.token:
            print('Error:', "Could not get access token")
            return None
        else:
            return result.token
    except Exception as e:
        print(f"Error getting access token: {str(e)}")
        return None


# Token will be initialized lazily to avoid double authentication in debug mode
_TOKEN = None

def get_token():
    """Get the access token, initializing it lazily if needed."""
    global _TOKEN
    if _TOKEN is None:
        print("Initializing access token...")
        _TOKEN = get_access_token()
    return _TOKEN

# Alternative: Check if we're in the main process to avoid double authentication
def get_token_safe():
    """Get token only in the main process to avoid double authentication in debug mode."""
    import os

    # In debug mode, the reloader process has WERKZEUG_RUN_MAIN set
    if os.environ.get('WERKZEUG_RUN_MAIN') == 'true' or not os.environ.get('FLASK_ENV') == 'development':
        return get_token()
    else:
        print("Skipping token initialization in reloader process")
        return None
