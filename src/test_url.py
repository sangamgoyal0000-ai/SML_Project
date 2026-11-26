from url_extractor import extract_article

url = input("Enter news article URL: ")

try:
    article = extract_article(url)

    print("\nTITLE:", article["title"])
    print("\nWORD COUNT:", article["word_count"])
    print("\nARTICLE TEXT:")
    print(article["text"][:1500])

except Exception as e:
    print("Error:", e)