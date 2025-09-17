"""
Data services for fetching data from various sources.
Handles Delta Lake tables, GraphQL API, and mock data.
"""

import os
import random

import requests
from auth import get_token
from azure.identity import DefaultAzureCredential
from deltalake import DeltaTable
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Configuration
GRAPHQL_URL = os.getenv("GRAPHQL_URL")
LAKEHOUSE_URL = os.getenv("LAKEHOUSE_URL")


# Mock data for PoC
mock_products = [
    {
        "id": f"product-{i}",
        "name": f"Brazilian {categories[i % len(categories)]} {i}",
        "description": "Experience the authentic taste of Brazil with this premium product. Made with the finest ingredients and traditional methods.",
        "price": round(random.uniform(20, 200), 2),
        "imageUrl": f"https://picsum.photos/400/300?random={i}",
        "category": categories[i % len(categories)],
        "rating": round(random.uniform(3, 5), 1),
        "stock": random.randint(0, 50),
        "details": "Our premium Brazilian product is sourced from sustainable farms in Brazil. Carefully crafted to perfection, this product reveals the true essence of Brazilian culture.\n\nMade in: Brazil\nWeight: 250g"
    }
    for i, categories in enumerate([
        "Coffee", "Crafts", "Food", "Beauty", "Fashion", "Home Decor", 
        "Coffee", "Crafts", "Food", "Beauty", "Fashion", "Home Decor",
        "Coffee", "Crafts", "Food", "Beauty", "Fashion", "Home Decor",
        "Coffee", "Crafts", "Food", "Beauty", "Fashion", "Home Decor"
    ])
]


def fetch_delta_table_data(table_name: str) -> list:
    """Fetch data from a Delta Lake table.
    
    Returns None if the required dependencies are not available or the fetch fails.
    """
    try:            
        # Get token for Azure Storage (not Fabric API)
        credential = DefaultAzureCredential()
        token = credential.get_token("https://storage.azure.com/.default").token
        storage_options = {
            "bearer_token": token,
            "use_fabric_endpoint": "true"
        }
        # Create DeltaTable instance with storage options
        delta_table = DeltaTable(f"{LAKEHOUSE_URL}/Tables/{table_name}", storage_options=storage_options)
        response = delta_table.to_pyarrow_table()
        # exclude products without category_name    
        return response.to_pylist()
    except Exception as e:
        print(f"Error fetching delta table data: {str(e)}")
        raise


def fetch_gql_data(query: str, variables: dict = None):
    """Fetch data from a GraphQL API.
    
    Returns None if the required dependencies are not available or the fetch fails.
    """
    try:
        token = get_token()
        if not token:
            print("Error: Could not get access token")
            return None
            
        headers = {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json'
        }
        
        response = requests.post(GRAPHQL_URL, json={'query': query, 'variables': variables}, 
                                headers=headers)
        return response.json()
    except Exception as e:
        print(f"Error fetching GraphQL data: {str(e)}")
        raise


def get_products_from_delta():
    """Get all products from Delta Lake table with fallback to mock data."""
    try:
        products = fetch_delta_table_data("Products")
        # exclude products without category_name
        products = [p for p in products if p.get("Category", None)]
        if products:
            return products
        else:
            print("No products returned from Delta Lake. Using mock data.")
            return mock_products
    except Exception as e:
        print(f"API error: {str(e)}. Using mock product data for PoC")
        return mock_products


def get_categories_from_delta():
    """Get all categories from Delta Lake table."""
    try:
        categories = fetch_delta_table_data("product_segments")
        return categories
    except Exception as e:
        print(f"API error: {str(e)}. Using mock categories data for PoC")
        raise


def get_similar_products_from_delta(product_id: str):
    """Get similar product recommendations from Delta Lake with fallback to mock data."""
    try:
        # Try to get products from Delta Lake for similar products
        products = fetch_delta_table_data("Products")
        if products:
            # Get 4 random products as similar products
            similar_products = random.sample(products, min(4, len(products)))
            return similar_products
        
        # Fall back to mock data
        print("Using mock similar products data for PoC")
        # Get 4 random products
        similar_products = random.sample(mock_products, min(4, len(mock_products)))
        return similar_products
    except Exception as e:
        # Return mock data if API call fails
        print(f"API error: {str(e)}. Using mock similar products data for PoC")
        return random.sample(mock_products, min(4, len(mock_products)))


def get_personal_recommendations_from_gql(user_id: str):
    """Get personalized product recommendations from GraphQL API."""
    try:
        query = """
        query
        ($customer_id: String!)
        {
        user_product_recommendations(first: 10, 
        orderBy:  {
           recommendation_ts_utc: DESC
        },
        filter:  {
        customer_id:  {
            startsWith: $customer_id
        },
        }
        ) {
        items {
            products {
               product_id
               Category
               product_segments {
                product_segment
               }
            }
        }
        } 
    } 
    """
        variables = {"customer_id": user_id[:-1]}
        result = fetch_gql_data(query, variables)
        return result["data"]["user_product_recommendations"]["items"]

    except Exception as e:
        # Return mock data if API call fails
        print(f"API error: {str(e)}. Using mock recommendations data for PoC")
        raise e


def find_mock_product_by_id(product_id: str):
    """Find a mock product by ID."""
    return next((p for p in mock_products if p["id"] == product_id), None)
