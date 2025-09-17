"""
Database connection management and utilities.
Handles Azure SQL Lakehouse connections with connection pooling.
"""

import os
import queue
import struct
import threading
from contextlib import contextmanager
from itertools import chain, repeat

# Try to import pyodbc, but don't fail if it's not available
try:
    import pyodbc
    PYODBC_AVAILABLE = True
except ImportError:
    print("Warning: pyodbc not available. Using mock data only.")
    PYODBC_AVAILABLE = False

from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database configuration
TDS_ENDPOINT = os.getenv("TDS_ENDPOINT")
DATABASE = os.getenv("DATABASE")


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
    if not PYODBC_AVAILABLE:
        return None
        
    try:
        credential = DefaultAzureCredential()
        databaseToken = credential.get_token('https://database.windows.net/')
        tokenstruct = _bytes2mswin_bstr(databaseToken.token.encode())

        conn_str = f"DRIVER={{ODBC Driver 18 for SQL Server}};SERVER={TDS_ENDPOINT};DATABASE={DATABASE};Encrypt=Yes;"

        return pyodbc.connect(conn_str, attrs_before={1256: tokenstruct})
    except Exception as e:
        print(f"Error creating database connection: {str(e)}")
        return None


@contextmanager
def get_db_connection():
    """Context manager for database connections to ensure proper cleanup."""
    conn = None
    try:
        conn = get_lakehouse_client()
        if conn:
            yield conn
        else:
            yield None
    except Exception as e:
        print(f"Database connection error: {str(e)}")
        yield None
    finally:
        if conn:
            try:
                conn.close()
            except Exception as e:
                print(f"Error closing database connection: {str(e)}")


class SimpleConnectionPool:
    """Simple connection pool for database connections."""
    
    def __init__(self, max_connections=5):
        self.max_connections = max_connections
        self.pool = queue.Queue(maxsize=max_connections)
        self.lock = threading.Lock()
        self.created_connections = 0
        
    def get_connection(self):
        """Get a connection from the pool or create a new one."""
        try:
            # Try to get an existing connection from the pool
            conn = self.pool.get_nowait()
            # Test if connection is still alive
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                cursor.close()
                return conn
            except Exception:
                # Connection is dead, create a new one
                conn.close()
                return self._create_connection()
        except queue.Empty:
            # No connections in pool, create a new one
            return self._create_connection()
    
    def _create_connection(self):
        """Create a new database connection."""
        with self.lock:
            if self.created_connections < self.max_connections:
                conn = get_lakehouse_client()
                if conn:
                    self.created_connections += 1
                return conn
            else:
                # Pool is full, wait for a connection to be returned
                return self.pool.get(timeout=10)
    
    def return_connection(self, conn):
        """Return a connection to the pool."""
        if conn:
            try:
                self.pool.put_nowait(conn)
            except queue.Full:
                # Pool is full, close the connection
                conn.close()
                with self.lock:
                    self.created_connections -= 1
    
    @contextmanager
    def connection(self):
        """Context manager for getting a connection from the pool."""
        conn = None
        try:
            conn = self.get_connection()
            yield conn
        finally:
            if conn:
                self.return_connection(conn)


# Global connection pool instance
connection_pool = SimpleConnectionPool(max_connections=5)
