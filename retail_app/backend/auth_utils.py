"""
Authentication utilities for Azure services.
Handles token management, caching, and refresh for various Azure APIs.
"""

import os
import struct
import time
from itertools import chain, repeat

# Try to import pyodbc, but don't fail if it's not available
try:
    import pyodbc
    PYODBC_AVAILABLE = True
except ImportError:
    print("Warning: pyodbc not available. Using mock data only.")
    PYODBC_AVAILABLE = False

import aiohttp
from azure.identity import AzureCliCredential
from deltalake import DeltaTable
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Azure AD / Entra ID Configuration
CLIENT_ID = os.getenv("CLIENT_ID")
CLIENT_SECRET = os.getenv("CLIENT_SECRET")
TENANT_ID = os.getenv("TENANT_ID")
AUTHORITY = f"https://login.microsoftonline.com/{TENANT_ID}"
SCOPE = [os.getenv("API_SCOPE")]

# GraphQL API Configuration
GRAPHQL_URL = os.getenv("GRAPHQL_URL")
LAKEHOUSE_URL = os.getenv("LAKEHOUSE_URL")
TDS_ENDPOINT = os.getenv("TDS_ENDPOINT")
DATABASE = os.getenv("DATABASE")

# Global credential and token management
_credential = None
_token_cache = {}
_token_cache_timeout = 300  # 5 minutes in seconds
_token_refresh_buffer = 60  # Refresh token 1 minute before expiry


def get_credential():
    """Get or create a shared Azure credential instance."""
    global _credential
    if _credential is None:
        _credential = AzureCliCredential()
    return _credential


def is_token_valid(token_data: dict, current_time: float) -> bool:
    """Check if a token is still valid (not expired and within refresh buffer)."""
    if not token_data or "timestamp" not in token_data:
        return False
    
    # Check if token is within the refresh buffer (refresh before actual expiry)
    time_since_issued = current_time - token_data["timestamp"]
    return time_since_issued < (_token_cache_timeout - _token_refresh_buffer)


def refresh_token(scope: str) -> str:
    """Force refresh a token for the given scope."""
    try:
        print(f"Refreshing token for scope: {scope}")
        print("If this is the first time or token expired, a browser window will open for authentication...")
        
        credential = get_credential()
        token_result = credential.get_token(scope)
        
        current_time = time.time()
        # Cache the new token with expiry information
        _token_cache[scope] = {
            "token": token_result.token, 
            "timestamp": current_time,
            "expires_at": current_time + _token_cache_timeout
        }
        
        print(f"Successfully refreshed token for scope: {scope}")
        print(f"Token will be cached for {_token_cache_timeout} seconds")
        return token_result.token
    except Exception as e:
        print(f"Error refreshing token for scope {scope}: {str(e)}")
        # Clear the cached token on refresh failure
        if scope in _token_cache:
            del _token_cache[scope]
        raise


def get_cached_token(scope: str) -> str:
    """Get a cached token for the given scope, or fetch/refresh a new one if needed."""
    current_time = time.time()

    # Check if we have a valid cached token
    if scope in _token_cache:
        token_data = _token_cache[scope]
        if is_token_valid(token_data, current_time):
            return token_data["token"]
        else:
            print(f"Token for scope {scope} is expired or near expiry, refreshing...")
            # Token is expired or near expiry, refresh it
            return refresh_token(scope)

    # No cached token or token is invalid, fetch a new one
    print(f"No valid cached token for scope {scope}, fetching new token...")
    return refresh_token(scope)


def clear_token_cache(scope: str = None):
    """Clear token cache for a specific scope or all scopes."""
    global _token_cache
    if scope:
        if scope in _token_cache:
            del _token_cache[scope]
            print(f"Cleared token cache for scope: {scope}")
    else:
        _token_cache.clear()
        print("Cleared all token caches")


def force_refresh_all_tokens():
    """Force refresh all cached tokens."""
    global _token_cache
    scopes_to_refresh = list(_token_cache.keys())
    for scope in scopes_to_refresh:
        try:
            refresh_token(scope)
        except Exception as e:
            print(f"Failed to refresh token for scope {scope}: {str(e)}")
            # Remove failed tokens from cache
            if scope in _token_cache:
                del _token_cache[scope]


def get_token_status():
    """Get the status of cached tokens."""
    current_time = time.time()
    token_status = {}
    
    for scope, token_data in _token_cache.items():
        time_since_issued = current_time - token_data["timestamp"]
        time_until_expiry = _token_cache_timeout - time_since_issued
        
        token_status[scope] = {
            "cached": True,
            "time_since_issued_seconds": round(time_since_issued, 2),
            "time_until_expiry_seconds": round(time_until_expiry, 2),
            "is_valid": is_token_valid(token_data, current_time),
            "expires_at": token_data.get("expires_at", token_data["timestamp"] + _token_cache_timeout)
        }
    
    return {
        "token_status": token_status,
        "cache_timeout_seconds": _token_cache_timeout,
        "refresh_buffer_seconds": _token_refresh_buffer
    }


def _bytes2mswin_bstr(value: bytes) -> bytes:
    """Convert a sequence of bytes into a (MS-Windows) BSTR (as bytes).

    See https://github.com/mkleehammer/pyodbc/issues/228#issuecomment-319190980
    for the original code.  It appears the input is converted to an
    MS-Windows BSTR (in 'Little-endian' format).

    See https://docs.microsoft.com/en-us/openspecs/windows_protocols/ms-dtyp\
       /692a42a9-06ce-4394-b9bc-5d2a50440168
    for more info on BSTR.

    :param value: the sequence of bytes to convert
    :return: the converted value (as a sequence of bytes)
    """

    encoded_bytes = bytes(chain.from_iterable(zip(value, repeat(0))))
    return struct.pack("<i", len(encoded_bytes)) + encoded_bytes


def get_lakehouse_client():
    """Get a connection to the Azure SQL Lakehouse.

    Returns None if the required dependencies are not available.
    """

    try:
        database_token = get_cached_token("https://database.windows.net/")
        tokenstruct = _bytes2mswin_bstr(database_token.encode())

        conn_str = f"DRIVER={{ODBC Driver 18 for SQL Server}};SERVER={TDS_ENDPOINT};DATABASE={DATABASE};Encrypt=Yes;"

        return pyodbc.connect(conn_str, attrs_before={1256: tokenstruct})
    except Exception as e:
        raise e


def fetch_delta_table_data(table_name: str, filters: dict = None) -> list:
    """Fetch data from a Delta Lake table.

    Returns None if the required dependencies are not available or the fetch fails.
    """
    try:
        # Get token for Azure Storage (not Fabric API)
        token = get_cached_token("https://storage.azure.com/.default")
        storage_options = {"bearer_token": token, "use_fabric_endpoint": "true"}
        # Create DeltaTable instance with storage options
        delta_table = DeltaTable(
            f"{LAKEHOUSE_URL}/Tables/{table_name}", storage_options=storage_options
        )
        response = delta_table.to_pyarrow_table(filters=filters)
        # exclude products without category_name
        return response.to_pylist()
    except Exception as e:
        print(f"Error fetching delta table data: {str(e)}")
        raise


async def fetch_gql_data(query: str, variables: dict = None, retry_on_auth_error: bool = True):
    """Fetch data from a GraphQL API with automatic token refresh on auth errors.

    Returns None if the required dependencies are not available or the fetch fails.
    """
    scope = "https://analysis.windows.net/powerbi/user_impersonation"
    
    try:
        token = get_cached_token(scope)

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(
                GRAPHQL_URL,
                json={"query": query, "variables": variables},
                headers=headers,
            ) as response:
                # Handle authentication errors with token refresh
                if response.status == 401 and retry_on_auth_error:
                    print("Received 401 error, refreshing token and retrying...")
                    # Clear the cached token and try again
                    clear_token_cache(scope)
                    return await fetch_gql_data(query, variables, retry_on_auth_error=False)
                
                # Handle both JSON and text responses
                content_type = response.headers.get("content-type", "")
                if "application/json" in content_type:
                    result = await response.json()
                    # Check for authentication errors in the response body
                    if (response.status == 401 or 
                        (isinstance(result, dict) and "error" in result and 
                         "authentication" in str(result.get("error", "")).lower())):
                        if retry_on_auth_error:
                            print("Authentication error in response, refreshing token and retrying...")
                            clear_token_cache(scope)
                            return await fetch_gql_data(query, variables, retry_on_auth_error=False)
                    return result
                else:
                    # If not JSON, try to parse as JSON anyway
                    text_response = await response.text()
                    print(f"GraphQL response (text/plain): {text_response}")
                    try:
                        import json
                        return json.loads(text_response)
                    except json.JSONDecodeError:
                        # If it's not valid JSON, return an error structure
                        return {
                            "error": "Invalid JSON response",
                            "raw_response": text_response,
                        }
    except Exception as e:
        print(f"Error fetching GraphQL data: {str(e)}")
        # If it's an authentication error and we haven't retried yet, try refreshing the token
        if retry_on_auth_error and ("authentication" in str(e).lower() or "unauthorized" in str(e).lower()):
            print("Authentication error detected, refreshing token and retrying...")
            clear_token_cache(scope)
            return await fetch_gql_data(query, variables, retry_on_auth_error=False)
        raise

