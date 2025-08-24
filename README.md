# Financial Policy Chatbot

An AI-powered chatbot that answers questions about financial policy documents using vector search and conversation memory.

## Features

- **Document Processing**: Extracts and chunks financial policy document content
- **Vector Search**: Uses FAISS for fast similarity search with sentence transformers
- **Conversation Memory**: Remembers recent conversation context for better responses
- **Context Enhancement**: Improves vague queries using conversation history

## Installation

1. **Clone the repository**
```bash
git clone <your-repository-url>
cd financial-policy-chatbot
```

2. **Install Python dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start
```bash
python chatbot.py
```

### Using with Your Document

1. **Prepare your document**: Replace the `DOCUMENT_TEXT` variable in `main()` function with your actual financial policy document content.

2. **Initialize and chat**:
```python
from chatbot import FinancialPolicyChatbot

# Load your document text
with open('your_document.txt', 'r') as f:
    document_text = f.read()

# Initialize chatbot
chatbot = FinancialPolicyChatbot()
chatbot.initialize(document_text)

# Start chatting
response = chatbot.chat("What are the main budget objectives?")
print(response)
```

## Example Conversations

```
You: What are the main budget objectives?
Bot: Based on the financial policy document:

The main budget objectives include maintaining a balanced budget over the economic cycle, maintaining low levels of debt, and providing the highest possible standard of government services. The strategic priorities also focus on maintaining a triple A credit rating and effective integration of economic and environmental considerations.

Source: Strategic Priorities, Financial Objectives and Measures

You: What about debt levels?
Bot: Based on the financial policy document:

The government aims to maintain low levels of debt as one of its key short-term financial objectives. This is part of maintaining prudent financial management and ensuring sustainable service delivery.

Source: Financial Objectives and Measures
```

## Architecture Overview

### 1. Document Processing (`DocumentProcessor`)
- **Chunking**: Splits document into manageable sections based on headers and content
- **Embedding**: Uses sentence-transformers to create vector representations
- **Indexing**: Builds FAISS index for fast similarity search

### 2. Conversation Memory (`ConversationMemory`)
- **Context Tracking**: Stores recent user interactions and bot responses
- **Topic Extraction**: Identifies key financial topics from conversation history
- **Query Enhancement**: Improves vague follow-up questions using context

### 3. Search & Response Generation
- **Vector Search**: Finds most relevant document chunks using cosine similarity
- **Response Synthesis**: Combines relevant chunks into coherent answers
- **Source Attribution**: Provides section references for transparency

## Technical Details

- **Embedding Model**: `all-MiniLM-L6-v2` (384-dimensional embeddings)
- **Search Backend**: FAISS with cosine similarity
- **Memory Window**: Keeps last 5 interactions for context
- **Chunk Size**: ~500 characters per chunk for optimal retrieval

## Customization

### Adjusting Search Parameters
```python
# Change number of search results
search_results = processor.search(query, k=5)

# Adjust similarity threshold
if score > 0.4:  # Higher threshold for more precise results
    relevant_content.append(chunk.content)
```

### Modifying Memory Settings
```python
# Change conversation memory size
memory = ConversationMemory(max_history=10)
```

### Document Processing Options
```python
# Adjust chunk size
sub_chunks = self._create_sub_chunks(content, max_length=300)
```

## File Structure
```
financial-policy-chatbot/
├── chatbot.py              # Main chatbot implementation
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── your_document.txt      # Your financial policy document
```

## Future Enhancements

- **Web Interface**: Add Flask/Streamlit UI
- **Database Storage**: Persist conversation history
- **Advanced NLP**: Better query understanding and response generation
- **Multi-document Support**: Handle multiple policy documents
- **Export Features**: Save conversations and generate reports

## Troubleshooting

### Common Issues

1. **FAISS Installation Error**:
   ```bash
   pip install faiss-cpu --no-cache
   ```

2. **Memory Issues with Large Documents**:
   - Reduce chunk size in `_create_sub_chunks()`
   - Process document in smaller sections

3. **Poor Search Results**:
   - Check similarity threshold in `_generate_response()`
   - Try different embedding models
   - Adjust chunk size for better context

## License

This project is for assessment purposes. Feel free to modify and extend as needed.