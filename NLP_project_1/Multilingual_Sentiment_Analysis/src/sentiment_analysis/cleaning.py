def clean_arabic_data(data, save_path=None):
    data = data.copy()

    data = data.dropna(
        subset=['review_description', 'rating']
    )

    data['review_description'] = (
        data['review_description'].astype(str).str.strip()
    )

    data['rating'] = (
        data['rating'].astype(str).str.lower().str.strip()
    )

    data = data[
        data['review_description'] != ''
    ]

    data = data[
        data['rating'].isin(['positive', 'negative', 'neutral'])
    ]

    data = data.drop_duplicates(
        subset=['review_description', 'rating']
    )

    if save_path:
        data.to_csv(save_path, index=False, encoding='utf-8-sig')

    return data


def clean_english_data(data, save_path=None):
    data = data.copy()

    data = data.dropna(
        subset=['review', 'sentiment']
    )

    data['review'] = (
        data['review'].astype(str).str.strip()
    )

    data['sentiment'] = (
        data['sentiment'].astype(str).str.lower().str.strip()
    )

    data = data[data['review'] != '']

    data = data[
        data['sentiment'].isin(['positive', 'negative'])
    ]

    data = data.drop_duplicates(
        subset=['review', 'sentiment']
    )

    if save_path is not None:
        data.to_csv(
            save_path,
            index=False,
            encoding='utf-8-sig'
        )

    return data