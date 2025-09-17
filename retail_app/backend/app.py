"""
Flask application with API routes for the retail application.
Handles product, category, and recommendation endpoints.
"""

from data_services import (
    find_mock_product_by_id,
    get_categories_from_delta,
    get_personal_recommendations_from_gql,
    get_products_from_delta,
    get_similar_products_from_delta,
)
from database import connection_pool
from flask import Flask, jsonify
from flask_cors import CORS

# Initialize Flask app
app = Flask(__name__)
CORS(app, origins=["http://127.0.0.1:3000", "http://localhost:3000"], allow_credentials=False, supports_credentials=False)


@app.route('/api/products', methods=['GET', 'OPTIONS'])
def get_products():
    """Get all products from the Delta Lake table or mock data."""
    try:
        products = get_products_from_delta()
        return jsonify(products)
    except Exception as e:
        print(f"Error in get_products: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500


@app.route('/api/products/<product_id>', methods=['GET'])
def get_product(product_id):
    """Get a specific product by ID or mock data."""
    try:
        with connection_pool.connection() as conn:
            if not conn:
                print("No database connection available. Using mock data.")
                # Find mock product by ID
                mock_product = find_mock_product_by_id(product_id)
                if mock_product:
                    return jsonify(mock_product)
                else:
                    return jsonify({"error": "Product not found"}), 404
            
            cursor = conn.cursor()
            sql_query = "SELECT * FROM Products WHERE product_id = ?" 
            cursor.execute(sql_query, product_id)
            
            # Get column names from cursor description
            columns = [column[0] for column in cursor.description]
            result = cursor.fetchone()
            
            if result:
                return jsonify(dict(zip(columns, result)))
            else:
                return jsonify({"error": "Product not found"}), 404

    except Exception as e:
        # Return mock data if API call fails
        print(f"API error: {str(e)}. Using mock product data for PoC")
        # Find mock product by ID
        mock_product = find_mock_product_by_id(product_id)
        if mock_product:
            return jsonify(mock_product)
        else:
            return jsonify({"error": "Product not found"}), 404


@app.route('/api/categories', methods=['GET'])
def get_categories():
    """Get all categories from the Delta Lake table or mock data."""
    try:
        categories = get_categories_from_delta()
        return jsonify(categories)
    except Exception as e:
        print(f"Error in get_categories: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500


@app.route('/api/recommendations/similar/<product_id>', methods=['GET'])
def get_similar_products(product_id):
    """Get similar product recommendations or mock data."""
    try:
        similar_products = get_similar_products_from_delta(product_id)
        return jsonify(similar_products)
    except Exception as e:
        print(f"Error in get_similar_products: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500


@app.route('/api/recommendations/personal/<user_id>', methods=['GET'])
def get_personal_recommendations(user_id):
    """Get personalized product recommendations or mock data."""
    try:
        recommendations = get_personal_recommendations_from_gql(user_id)
        return jsonify(recommendations)
    except Exception as e:
        print(f"Error in get_personal_recommendations: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500


if __name__ == '__main__':
    app.run(debug=True)