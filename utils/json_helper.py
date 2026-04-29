"""
utils/json_helpers.py
─────────────────────
Helper functions for loading JSON and converting it into LangChain Documents.
"""

import json
from langchain.schema import Document
from config.settings import settings

def load_json():
    """
    Load JSON file.
    """
    with open(settings.JSON_FILE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def clean_price(price_str):
    """
    Convert '2,999' → 2999
    """
    try:
        return int(str(price_str).replace(",", "").strip())
    except:
        return None


def parse_product_details(details_list):
    """
    Convert list of dicts → readable string
    """
    try:
        return " ".join([
            f"{list(d.keys())[0]}: {list(d.values())[0]}"
            for d in details_list
        ])
    except:
        return ""

def clean_metadata(metadata: dict):
    return {k: v for k, v in metadata.items() if v is not None}

def json_to_documents(data):
    """
    Convert JSON rows → LangChain Documents
    """

    documents = []

    for row in data:

        # 🔹 Clean fields
        actual_price = clean_price(row.get("actual_price"))
        selling_price = clean_price(row.get("selling_price"))
        try:
            rating = float(row.get("average_rating")) if row.get("average_rating") else None
        except:
            rating = None
        details = parse_product_details(row.get("product_details", []))

        # 🔹 Build meaningful text (for embeddings)
        content = f"""
        Product: {row.get('title')}
        Brand: {row.get('brand')}
        Category: {row.get('category')} - {row.get('sub_category')}
        Description: {row.get('description')}
        Price: ₹{selling_price} (Original: ₹{actual_price}, Discount: {row.get('discount')})
        Rating: {rating}
        Features: {details}
        """

        # 🔹 Metadata (for filtering + agents)
        metadata = {
            "id": row.get("_id"),
            "pid": row.get("pid"),
            "brand": row.get("brand"),
            "category": row.get("category"),
            "sub_category": row.get("sub_category"),
            "seller": row.get("seller"),
            "selling_price": selling_price,
            "actual_price": actual_price,
            "discount": row.get("discount"),
            "rating": rating,
            "in_stock": not row.get("out_of_stock", False),
        }

        metadata = clean_metadata(metadata)

        doc = Document(
            page_content=content.strip(),
            metadata=metadata
        )

        documents.append(doc)

    return documents