# Financial Policy Document Chatbot
# AI Developer Assessment Solution

import os
import re
import json
from typing import List, Dict, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from dataclasses import dataclass
from datetime import datetime

@dataclass
class DocumentChunk:
    """Represents a chunk of the document with metadata"""
    content: str
    section: str
    page_ref: str
    chunk_id: int

class ConversationMemory:
    """Handles conversation context and memory"""
    
    def __init__(self, max_history: int = 5):
        self.max_history = max_history
        self.conversation_history = []
        self.current_context = {}
    
    def add_interaction(self, user_input: str, bot_response: str, context: Dict = None):
        """Add user-bot interaction to memory"""
        interaction = {
            'timestamp': datetime.now().isoformat(),
            'user_input': user_input,
            'bot_response': bot_response,
            'context': context or {}
        }
        self.conversation_history.append(interaction)
        
        # Keep only recent history
        if len(self.conversation_history) > self.max_history:
            self.conversation_history.pop(0)
    
    def get_recent_context(self) -> str:
        """Get recent conversation context for better understanding"""
        if not self.conversation_history:
            return ""
        
        context_parts = []
        for interaction in self.conversation_history[-3:]:  # Last 3 interactions
            context_parts.append(f"User: {interaction['user_input']}")
            context_parts.append(f"Bot: {interaction['bot_response'][:100]}...")
        
        return "\n".join(context_parts)
    
    def extract_topics_from_history(self) -> List[str]:
        """Extract key topics from recent conversation"""
        topics = set()
        for interaction in self.conversation_history:
            # Simple keyword extraction
            keywords = re.findall(r'\b(budget|debt|infrastructure|superannuation|assets|revenue|taxation|GSP)\b', 
                                interaction['user_input'].lower())
            topics.update(keywords)
        return list(topics)

class DocumentProcessor:
    """Processes the financial policy document and creates searchable chunks"""
    
    def __init__(self):
        self.chunks = []
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.embeddings = None
    
    def process_document(self, document_text: str) -> List[DocumentChunk]:
        """Process document into searchable chunks"""
        
        # Split document into sections based on headers and content structure
        sections = self._identify_sections(document_text)
        
        chunk_id = 0
        for section_name, content in sections.items():
            # Further split large sections into smaller chunks
            sub_chunks = self._create_sub_chunks(content, max_length=500)
            
            for i, chunk_content in enumerate(sub_chunks):
                if len(chunk_content.strip()) > 50:  # Only keep substantial chunks
                    chunk = DocumentChunk(
                        content=chunk_content.strip(),
                        section=section_name,
                        page_ref=f"Section: {section_name}",
                        chunk_id=chunk_id
                    )
                    self.chunks.append(chunk)
                    chunk_id += 1
        
        return self.chunks
    
    def _identify_sections(self, text: str) -> Dict[str, str]:
        """Identify major sections in the document"""
        sections = {}
        
        # Key sections based on the document structure
        section_patterns = {
            "Financial Policy Objectives": r"FINANCIAL POLICY OBJECTIVES AND STRATEGIES.*?(?=Table|Financial Objectives)",
            "Strategic Priorities": r"Strategic Priorities.*?(?=Financial Objectives|Table)",
            "Financial Objectives and Measures": r"Financial Objectives and Key Measures.*?(?=Maintain a Balanced Budget)",
            "Balanced Budget": r"Maintain a Balanced Budget.*?(?=Table 1\.2\.3|Maintain the Capital)",
            "Capital Infrastructure": r"Maintain the Capital Infrastructure.*?(?=Table 1\.2\.4|Maintain net interest)",
            "Net Interest": r"Maintain net interest cost.*?(?=Table 1\.2\.5|Maintain levels of taxation)",
            "Taxation Levels": r"Maintain levels of taxation.*?(?=Table 1\.2\.6|Maintain or increase)",
            "Net Assets": r"Maintain or increase the Territory's Net Assets.*?(?=90% coverage|Table 1\.2\.7)",
            "Superannuation": r"90% coverage of accrued superannuation.*?(?=Principles|Table)",
            "Responsible Financial Management": r"Principles of Responsible Financial Management.*"
        }
        
        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            if match:
                sections[section_name] = match.group(0)
        
        # If no sections found, treat entire text as one section
        if not sections:
            sections["Financial Policy Document"] = text
        
        return sections
    
    def _create_sub_chunks(self, text: str, max_length: int = 500) -> List[str]:
        """Create smaller chunks from section text"""
        sentences = re.split(r'[.!?]+', text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            if len(current_chunk + sentence) < max_length:
                current_chunk += sentence + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def build_search_index(self):
        """Build FAISS index for vector search"""
        if not self.chunks:
            raise ValueError("No chunks to index. Process document first.")
        
        # Create embeddings for all chunks
        texts = [chunk.content for chunk in self.chunks]
        self.embeddings = self.model.encode(texts)
        
        # Build FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)
        
        print(f"Built search index with {len(self.chunks)} chunks")
    
    def search(self, query: str, k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        """Search for relevant chunks using vector similarity"""
        if self.index is None:
            raise ValueError("Search index not built. Call build_search_index() first.")
        
        # Encode query
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        return results

class FinancialPolicyChatbot:
    """Main chatbot class that combines document processing and conversation memory"""
    
    def __init__(self):
        self.processor = DocumentProcessor()
        self.memory = ConversationMemory()
        self.is_initialized = False
    
    def initialize(self, document_text: str):
        """Initialize the chatbot with the document"""
        print("Processing document...")
        self.processor.process_document(document_text)
        
        print("Building search index...")
        self.processor.build_search_index()
        
        self.is_initialized = True
        print(f"Chatbot initialized with {len(self.processor.chunks)} document chunks")
    
    def _enhance_query_with_context(self, query: str) -> str:
        """Enhance user query with conversation context"""
        recent_topics = self.memory.extract_topics_from_history()
        
        # If query is vague and we have context, enhance it
        vague_queries = ['what about', 'tell me more', 'and that', 'what else']
        if any(vague in query.lower() for vague in vague_queries) and recent_topics:
            enhanced_query = f"{query} {' '.join(recent_topics)}"
            return enhanced_query
        
        return query
    
    def _generate_response(self, query: str, search_results: List[Tuple[DocumentChunk, float]]) -> str:
        """Generate response based on search results"""
        if not search_results:
            return "I couldn't find specific information about that in the financial policy document. Could you rephrase your question or ask about budget, debt, infrastructure, taxation, or other financial topics?"
        
        # Combine relevant chunks
        relevant_content = []
        sources = []
        
        for chunk, score in search_results:
            if score > 0.3:  # Only include reasonably relevant results
                relevant_content.append(chunk.content)
                sources.append(f"{chunk.section}")
        
        if not relevant_content:
            return "I found some potentially related information, but it doesn't seem directly relevant to your question. Could you be more specific?"
        
        # Create response
        response_parts = []
        response_parts.append("Based on the financial policy document:")
        response_parts.append("\n")
        
        # Combine and summarize the content
        combined_content = " ".join(relevant_content[:2])  # Use top 2 results
        
        # Simple extractive summarization - find most relevant sentences
        sentences = re.split(r'[.!?]+', combined_content)
        relevant_sentences = [s.strip() for s in sentences if len(s.strip()) > 20][:3]
        
        response_parts.extend(relevant_sentences)
        response_parts.append(f"\n\nSource: {', '.join(set(sources[:2]))}")
        
        return "\n".join(response_parts)
    
    def chat(self, user_input: str) -> str:
        """Main chat function"""
        if not self.is_initialized:
            return "Chatbot not initialized. Please initialize with document first."
        
        # Enhance query with context
        enhanced_query = self._enhance_query_with_context(user_input)
        
        # Search for relevant information
        search_results = self.processor.search(enhanced_query, k=3)
        
        # Generate response
        response = self._generate_response(user_input, search_results)
        
        # Store in conversation memory
        context = {
            'search_results_count': len(search_results),
            'enhanced_query': enhanced_query
        }
        self.memory.add_interaction(user_input, response, context)
        
        return response
    
    def get_conversation_summary(self) -> str:
        """Get a summary of the conversation"""
        if not self.memory.conversation_history:
            return "No conversation history yet."
        
        return f"Conversation history ({len(self.memory.conversation_history)} interactions):\n" + \
               self.memory.get_recent_context()

# Example usage and testing
def main():
    # Sample document text (you would load your actual document here)
    DOCUMENT_TEXT = """
    1.2 FINANCIAL POLICY OBJECTIVES AND STRATEGIES STATEMENT
    The presentation and preparation of the Territory's Budget is provided for in sections 11 and 11A of the Financial Management Act 1996 (the Act).
    
    Strategic Priorities and Financial Policy
    In this budget, the Government continues its commitment to the principles of responsible financial management.
    The financial objectives and the key measures below outline the Government's financial policy. Strategic priorities, as they relate to the Territory's Budget, are summarised as:
    • maintain a balanced budget over the economic cycle;
    • maintain low levels of debt;
    • provide the highest possible standard of government services;
    • service delivery which focuses on people, the environment and building prosperity;
    • maintain a triple A credit rating; and
    • effective integration of economic and environmental considerations to promote sustainability of service delivery.
    
    Financial Objectives and Key Measures
    The following table provides the short-term and long-term financial objectives of the Government.
    
    Short Term Financial Objectives:
    - Maintain a Triple A credit rating
    - Maintain low levels of debt
    - Strategic approach to the capital works program
    - Provision of the highest possible standard of Government services
    
    Long Term Financial Objectives:
    - Maintain Territory infrastructure
    - Make adequate provision for long-term liabilities
    - Minimise risk to Territory finances and assets
    
    Key Measures include maintaining a balanced budget over the economic cycle and 90% coverage of accrued superannuation liabilities by 2039-2040.
    """
    
    # Initialize chatbot
    chatbot = FinancialPolicyChatbot()
    chatbot.initialize(DOCUMENT_TEXT)
    
    # Interactive chat loop
    print("Financial Policy Chatbot initialized!")
    print("Ask questions about the financial policy document. Type 'quit' to exit.")
    print("-" * 60)
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        response = chatbot.chat(user_input)
        print(f"\nBot: {response}")

if __name__ == "__main__":
    main()