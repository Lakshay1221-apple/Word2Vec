# Word2Vec Embedding Model

This project demonstrates the implementation and usage of **Word2Vec**, a popular word embedding technique that converts words into dense vector representations.

## Overview

Word2Vec is an unsupervised learning algorithm that learns word associations from a corpus of text. It creates vector representations where semantically similar words have similar vectors, enabling mathematical operations on word meanings.

## Project Features

This notebook implements:

- **Text Preprocessing**: Tokenization and lowercasing of a machine learning corpus
- **Word2Vec Model Training**: Using Gensim with Skip-gram architecture
- **Vector Embeddings**: Converting words into 100-dimensional vectors
- **Semantic Similarity**: Computing similarity between word pairs
- **Neighborhood Discovery**: Finding most similar words to a given term
- **Sentence Vectors**: Aggregating word vectors to create sentence-level representations

## Dataset

The corpus contains 69 sentences covering:
- Core Machine Learning & Data Foundations
- Deep Learning & Neural Networks
- Natural Language Processing (NLP) & Transformers
- Computer Vision & Robotics
- AI Ethics, Deployment, & Future Trends

## Requirements

```
numpy
pandas
matplotlib
seaborn
gensim
nltk
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Or individually:

```bash
pip install numpy pandas matplotlib seaborn gensim nltk
```

## Model Parameters

- **Vector Size**: 100 dimensions
- **Window Size**: 5 (context window)
- **Min Count**: 1 (minimum word frequency)
- **Architecture**: Skip-gram (sg=1)
- **Workers**: 4 (parallel training threads)

## Key Operations

### 1. **Load & Tokenize Data**
```python
tokenized_corpus = [word_tokenize(sentence.lower()) for sentence in corpus]
```

### 2. **Train Model**
```python
model = gensim.models.Word2Vec(
    sentences=tokenized_corpus,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    sg=1  # Skip-gram
)
```

### 3. **Get Word Vector**
```python
model.wv['learning']  # 100-dimensional vector
```

### 4. **Find Similar Words**
```python
model.wv.most_similar('learning')  # Top semantically similar words
```

### 5. **Compute Word Similarity**
```python
similarity = model.wv.similarity('learning', 'machine')
```

### 6. **Create Sentence Vectors**
```python
sentence_vectors = np.mean([model.wv[word] for word in sentence if word in model.wv], axis=0)
```

## Architecture Details

**Skip-gram Model**: Predicts context words from a target word
- Efficient for smaller datasets
- Better at capturing semantic relationships
- Alternative: CBOW (sg=0) predicts target from context

## Usage

Run the Jupyter notebook:

```bash
jupyter notebook word2vec.ipynb
```

Execute cells sequentially to:
1. Import dependencies
2. Download NLTK resources
3. Prepare the corpus
4. Train the Word2Vec model
5. Explore embeddings and similarities

## Applications

- **Similarity Search**: Find semantically related documents or products
- **Clustering**: Group similar words or sentences
- **Recommendation Systems**: Identify related items
- **Feature Engineering**: Use embeddings as input for downstream ML models
- **Text Analysis**: Quantify semantic relationships

## Notes

- The model learns from the provided domain-specific corpus
- Word similarity results depend on corpus size and quality
- For production use, train on larger, more diverse datasets
- Consider using pre-trained models (e.g., Word2Vec on Google News) for general purposes

## Resources

- [Gensim Word2Vec Documentation](https://radimrehurek.com/gensim/models/word2vec.html)
- [NLTK Documentation](https://www.nltk.org/)
- [Word2Vec Paper](https://arxiv.org/abs/1310.4546)

## License

This project is open source and available for educational purposes.
