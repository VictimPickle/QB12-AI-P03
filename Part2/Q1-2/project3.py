import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

API_KEY = "tpsg-JS3HPW4K3R72jfAKQHTl45KvLGCP7K9"
BASE_URL = "https://api.metisai.ir/openai/v1"

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)


def load_and_prepare_data(target_product_id):
    df_comments = pd.read_csv('digikala-comments.csv', low_memory=False)
    df_products = pd.read_csv('digikala-products.csv', low_memory=False)


    product_info = df_products[df_products['id'] == target_product_id]
    product_title = product_info['title_fa'].values[0] if not product_info.empty else f"محصول کد {target_product_id}"


    comments = df_comments[df_comments['product_id'] == target_product_id].copy()

    if comments.empty:
        return product_title, comments


    comments.fillna({'title': '', 'body': '', 'advantages': '', 'disadvantages': ''}, inplace=True)


    comments['combined_text'] = (
            "عنوان: " + comments['title'].str.strip() + " | " +
            "متن: " + comments['body'].str.strip() + " | " +
            "نقاط قوت: " + comments['advantages'].str.strip() + " | " +
            "نقاط ضعف: " + comments['disadvantages'].str.strip()
    )


    comments['word_count'] = comments['combined_text'].apply(lambda text: len(text.split()))
    comments = comments[comments['word_count'] >= 3].copy()

    return product_title, comments.reset_index(drop=True)


def build_faiss_index(df_comments):
    embedder = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    corpus = df_comments['combined_text'].tolist()

    embeddings = embedder.encode(corpus, convert_to_numpy=True)
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return embedder, index


def ask_product_assistant(product_id, user_query, top_k=4):
    print(f"\nfiltering comments for : {product_id}...")
    product_title, df_comments = load_and_prepare_data(product_id)

    if df_comments.empty:
        return "no comments found."

    print(f": number of comments after cleaning: {len(df_comments)}")
    print(f"2. finding similar comments ")
    embedder, index = build_faiss_index(df_comments)


    query_embedding = embedder.encode([user_query], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, top_k)


    retrieved_context = ""
    for idx in indices[0]:
        if idx != -1:
            comment_id = df_comments.iloc[idx]['id']
            text = df_comments.iloc[idx]['combined_text']
            retrieved_context += f"- شناسه نظر [{comment_id}]: {text}\n"


    prompt = f"""شما یک دستیار هوشمند تحلیل‌گر محصولات هستید.
نام محصول: {product_title}
سوال کاربر: "{user_query}"

شواهد متنی (نظرات واقعی خریداران):
{retrieved_context}

دستورالعمل:
۱. فقط و فقط بر اساس شواهد متنی بالا به سوال پاسخ دهید.
۲. حتماً در انتهای هر ادعا یا نقطه نظر، شناسه نظر مربوطه را به صورت [شناسه] ارجاع دهید.
۳. اگر در شواهد بالا پاسخی برای سوال کاربر وجود نداشت، ذکر کنید که در نظرات خریداران اشاره‌ای به این موضوع نشده است."""

    print("[۳/۴] در حال ارسال درخواست به API متیس...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "تو یک دستیار تحلیل‌گر دقیق و مستند هستی."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    print("4.answer made:")
    return response.choices[0].message.content


if __name__ == "__main__":

    print("سیستم هوشمند تحلیل محصولات")


    try:
        product_input = input(" شناسه محصول (Product ID) را وارد کنید: ")
        target_product_id = int(product_input)

        user_query = input("سوال خود را درباره این محصول بپرسید: ")

        answer = ask_product_assistant(target_product_id, user_query)

        print("\n")
        print("پاسخ نهایی سیستم:")

        print(answer)


    except ValueError:
        print(" خطای ورودی: شناسه محصول باید یک عدد باشد.")
    except Exception as e:
        print(f" خطا در اجرای برنامه: {e}")