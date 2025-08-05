import pyodbc
import json
import os
from sentence_transformers import SentenceTransformer
from datetime import datetime
import requests

# --- NOTA DE VERSÃO ---
# Esta versão do script NÃO gerencia o índice vetorial automaticamente.
# O usuário é responsável por:
# 1. Criar o índice manualmente no SQL Server.
# 2. Desabilitar o índice antes de adicionar novos dados.
# 3. Reconstruir o índice após adicionar dados.

OLLAMA_MODEL = "gemma3:12b"  # Altere para o modelo que você tem
OLLAMA_URL = "http://192.168.1.220:11434/api/generate"  # URL corrigida para API do Ollama

class QASystem:
    def __init__(self):
        # Configurações do SQL Server 2025
        self.SQL_SERVER = "192.168.1.150"  # Altere conforme necessário
        self.DATABASE = "VectorDB"     # Altere conforme necessário
        self.USERNAME = "salomao"           # Altere conforme necessário
        self.PASSWORD = "xxx"  # Altere conforme necessário

        
        # Dimensão do vetor do modelo all-MiniLM-L6-v2
        self.VECTOR_DIMENSION = 384
        
        # Inicializar modelo de embeddings
        print("🔄 Carregando modelo de embeddings...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Modelo carregado com sucesso!")
        
        # Conectar ao banco de dados
        self.connection = None
        self.cursor = None
        self.connect_database()
        
    def connect_database(self):
        """Conecta ao banco de dados SQL Server 2025"""
        try:
            connection_string = (
                f"DRIVER={{ODBC Driver 18 for SQL Server}};"
                f"SERVER={self.SQL_SERVER};"
                f"DATABASE={self.DATABASE};"
                f"UID={self.USERNAME};"
                f"PWD={self.PASSWORD};"
                f"TrustServerCertificate=yes;"
            )
            
            self.connection = pyodbc.connect(connection_string)
            self.cursor = self.connection.cursor()
            
            # Verificar versão do SQL Server
            self.cursor.execute("SELECT @@VERSION")
            version = self.cursor.fetchone()[0]
            print(f"📊 Versão do SQL Server: {version[:50]}...")
            
            self.create_table()
            # self.create_vector_index() # MODIFICADO: Chamada desativada
            print("✅ Conectado ao banco de dados com sucesso!")
            
        except Exception as e:
            print(f"❌ Erro ao conectar ao banco de dados: {e}")
            print("Verifique se:")
            print("- O SQL Server 2025 está rodando")
            print("- As credenciais estão corretas")
            print("- O banco de dados existe")
            print("- O suporte a vetores está habilitado")
            return False
        return True
    
    def create_table(self):
        """Cria a tabela com suporte nativo a vetores do SQL Server 2025"""
        try:
            # Verificar se a tabela existe
            self.cursor.execute("SELECT COUNT(*) FROM sys.tables WHERE name = 'qa_collection'")
            table_exists = self.cursor.fetchone()[0] > 0
            
            if table_exists:
                print("✅ Tabela 'qa_collection' já existe.")
                return

            print("🔄 Criando tabela 'qa_collection'...")
            table_sql = f"""
            CREATE TABLE qa_collection (
                id INT IDENTITY(1,1) PRIMARY KEY,
                question NVARCHAR(MAX) NOT NULL,
                answer NVARCHAR(MAX) NOT NULL,
                embedding VECTOR({self.VECTOR_DIMENSION}) NOT NULL,
                timestamp DATETIME2 DEFAULT GETDATE(),
                created_by NVARCHAR(100) DEFAULT SYSTEM_USER
            )
            """
            self.cursor.execute(table_sql)
            self.connection.commit()
            print("✅ Tabela criada com sucesso!")

        except Exception as e:
            print(f"❌ Erro ao criar/verificar tabela: {e}")

    def create_vector_index(self):
        """
        MODIFICADO: Esta função foi desativada.
        O índice vetorial deve ser criado e gerenciado manualmente no SQL Server.
        """
        print("\n" + "─"*70)
        print("ℹ️ AVISO: A criação automática do índice vetorial está desabilitada.")
        print("ℹ️ Para ativar a busca aproximada (ANN), crie o índice manualmente:")
        print("   CREATE VECTOR INDEX IX_qa_collection_embedding_vector ON qa_collection (embedding) WITH (METRIC = 'cosine', TYPE = 'DiskANN');")
        print("─"*70 + "\n")
        return
    
    def add_qa(self, question, answer):
        """
        Adiciona uma pergunta e resposta ao banco.
        IMPORTANTE: O índice vetorial deve ser DESABILITADO manualmente antes de usar esta função.
        """
        print("⚠️ Lembrete: para esta operação funcionar, o índice vetorial deve estar desabilitado.")
        print("   Comando: ALTER INDEX IX_qa_collection_embedding_vector ON qa_collection DISABLE;")
        try:
            # Gerar embedding
            embedding_list = self.model.encode(question).tolist()
            
            # Formatar a query de inserção
            embedding_values = ','.join(['?' for _ in embedding_list])
            sql_insert = f"""
                INSERT INTO qa_collection (question, answer, embedding) 
                VALUES (?, ?, CAST(JSON_ARRAY({embedding_values}) AS VECTOR({self.VECTOR_DIMENSION})))
            """
            
            # Executar a inserção
            self.cursor.execute(sql_insert, [question, answer] + embedding_list)
            self.connection.commit()
            
            print("✅ Pergunta e resposta adicionadas com sucesso!")
            print("ℹ️ Não se esqueça de reconstruir o índice para reativar as buscas rápidas.")
            print("   Comando: ALTER INDEX IX_qa_collection_embedding_vector ON qa_collection REBUILD;")
            return True
            
        except pyodbc.ProgrammingError as e:
            print(f"❌ Erro de programação SQL ao adicionar pergunta: {e}")
            # Erro específico quando o índice está ativo
            if "42231" in str(e):
                print("\n👉 DICA: Este erro (42231) geralmente significa que você tentou inserir dados")
                print("   com o índice vetorial ATIVO. Desabilite-o primeiro.")
            return False
        except Exception as e:
            print(f"❌ Erro inesperado ao adicionar pergunta: {e}")
            return False

    def search_similar_questions(self, query, top_k=3, use_approximate=True):
        """Busca perguntas similares. Usará o índice vetorial se estiver ativo."""
        try:
            self.cursor.execute("SELECT COUNT(*) FROM qa_collection")
            if self.cursor.fetchone()[0] == 0:
                print("📝 Nenhuma pergunta encontrada no banco de dados.")
                return []
            
            query_embedding = self.model.encode(query).tolist()
            embedding_str = '[' + ','.join(map(str, query_embedding)) + ']'

            # A query funciona com ou sem índice. O otimizador do SQL Server decide.
            sql_query = f"""
                SELECT TOP ({top_k})
                    id, question, answer, 
                    VECTOR_DISTANCE('cosine', embedding, CAST(? AS VECTOR({self.VECTOR_DIMENSION}))) as distance
                FROM qa_collection
                ORDER BY distance ASC
            """
            
            self.cursor.execute(sql_query, embedding_str)
            
            results = []
            for row in self.cursor.fetchall():
                results.append({
                    "id": row[0],
                    "question": row[1],
                    "answer": row[2],
                    "distance": float(row[3]),
                    "similarity": 1 - float(row[3])
                })
            
            return results
            
        except Exception as e:
            print(f"❌ Erro ao buscar perguntas similares: {e}")
            # Verifica se o erro pode ser índice desabilitado
            if "9904" in str(e):
                 print("\n👉 DICA: Este erro (9904) pode indicar que o índice vetorial está desabilitado.")
                 print("   Reconstrua-o com: ALTER INDEX IX_qa_collection_embedding_vector ON qa_collection REBUILD;")
            return []
    
    def query_ollama(self, question):
        """Consulta o modelo Ollama local"""
        try:
            data = {
                "model": OLLAMA_MODEL,
                "prompt": f"Responda de forma clara e concisa: {question}",
                "stream": False
            }
            print("🤖 Consultando Ollama...")
            response = requests.post(OLLAMA_URL, json=data, timeout=60)
            response.raise_for_status()
            return response.json().get("response", "N/A")
        except requests.exceptions.RequestException as e:
            print(f"❌ Erro ao conectar com o Ollama: {e}")
            return None
        
    def answer_question(self, question):
        """Responde uma pergunta consultando primeiro o banco, depois o Ollama"""
        print(f"\n🔍 Buscando resposta para: '{question}'")
        
        similar_questions = self.search_similar_questions(question, top_k=1)
        
        if similar_questions and similar_questions[0]["distance"] < 0.2:
            result = similar_questions[0]
            print(f"📚 Resposta encontrada no banco de dados!")
            print(f"📊 Similaridade: {result['similarity']:.2%}")
            return result["answer"]
        
        print("🔍 Pergunta não encontrada no banco. Consultando Ollama...")
        ollama_answer = self.query_ollama(question)
        
        if ollama_answer:
            print("💾 Salvando nova resposta no banco de dados...")
            self.add_qa(question, ollama_answer)
            return ollama_answer
        
        return "❌ Não foi possível obter uma resposta."
    
    def list_stored_questions(self):
        """Lista todas as perguntas armazenadas"""
        try:
            self.cursor.execute("SELECT id, question, timestamp FROM qa_collection ORDER BY timestamp DESC")
            questions = self.cursor.fetchall()
            if not questions:
                print("📝 Nenhuma pergunta armazenada.")
                return
            
            print(f"\n📚 Perguntas armazenadas ({len(questions)} total):")
            for row in questions:
                print(f"  ID: {row.id}, Pergunta: {row.question[:70]}...")
        except Exception as e:
            print(f"❌ Erro ao listar perguntas: {e}")
            
    def get_database_info(self):
        """Obtém informações sobre o banco de dados"""
        try:
            self.cursor.execute("SELECT COUNT(*) FROM qa_collection")
            count = self.cursor.fetchone()[0]
            
            self.cursor.execute("""
                SELECT name, is_disabled FROM sys.indexes 
                WHERE object_id = OBJECT_ID('qa_collection') AND name = 'IX_qa_collection_embedding_vector'
            """)
            index_info = self.cursor.fetchone()
            
            print("\n📊 Informações do Banco de Dados:")
            print(f"   Total de perguntas: {count}")
            print(f"   Dimensão dos vetores: {self.VECTOR_DIMENSION}")
            if index_info:
                status = "❌ Inativo/Desabilitado" if index_info.is_disabled else "✅ Ativo"
                print(f"   Índice vetorial ('{index_info.name}'): {status}")
            else:
                print("   Índice vetorial: ⚠️ Não encontrado")
                
        except Exception as e:
            print(f"❌ Erro ao obter informações do banco: {e}")

    # As funções run_menu e as demais permanecem as mesmas do seu código original
    # Para economizar espaço, elas não foram repetidas aqui, mas devem ser incluídas no seu arquivo final.
    # ... (cole o restante das funções: clear_database, backup_database, benchmark_search, run_menu, __del__, main) ...
    def run_menu(self):
        """Executa o menu principal"""
        self.create_vector_index() # Exibe o aviso inicial
        while True:
            print("\n" + "="*70)
            print("🤖 SISTEMA Q&A - SQL Server 2025 (Gerenciamento Manual de Índice)")
            print("="*70)
            print("1. 💬 Fazer uma pergunta")
            print("2. ➕ Adicionar pergunta/resposta manualmente")
            print("3. 📚 Listar perguntas armazenadas")
            print("4. 🔍 Buscar perguntas similares")
            print("5. 📊 Informações do banco de dados")
            print("6. 🗑️  Limpar banco de dados (requer índice desabilitado)")
            print("7. ❌ Sair")
            print("-"*70)
            
            try:
                choice = input("Escolha uma opção (1-7): ").strip()
                
                if choice == "1":
                    question = input("\n❓ Digite sua pergunta: ").strip()
                    if question:
                        answer = self.answer_question(question)
                        print(f"\n💡 Resposta:\n{answer}")
                
                elif choice == "2":
                    question = input("\n❓ Digite a pergunta: ").strip()
                    answer = input("💡 Digite a resposta: ").strip()
                    if question and answer:
                        self.add_qa(question, answer)
                
                elif choice == "3":
                    self.list_stored_questions()
                
                elif choice == "4":
                    query = input("\n🔍 Digite o termo de busca: ").strip()
                    if query:
                        results = self.search_similar_questions(query, top_k=5)
                        if results:
                            print(f"\n📋 Perguntas similares encontradas:")
                            for i, r in enumerate(results, 1):
                                print(f"{i}. Sim: {r['similarity']:.2%} | {r['question']}")
                        else:
                            print("❌ Nenhum resultado encontrado.")

                elif choice == "5":
                    self.get_database_info()

                elif choice == "6":
                    print("⚠️ Esta operação apagará todos os dados da tabela.")
                    print("⚠️ O índice vetorial deve estar DESABILITADO para que funcione.")
                    confirm = input("Digite 'CONFIRMAR' para prosseguir: ")
                    if confirm == "CONFIRMAR":
                        self.cursor.execute("DELETE FROM qa_collection")
                        self.connection.commit()
                        print("✅ Tabela limpa com sucesso.")
                    else:
                        print("❌ Operação cancelada.")
                
                elif choice == "7":
                    print("\n👋 Obrigado por usar o sistema Q&A!")
                    break
                
                else:
                    print("❌ Opção inválida.")
            
            except KeyboardInterrupt:
                print("\n\n👋 Sistema encerrado pelo usuário.")
                break
            except Exception as e:
                print(f"❌ Erro inesperado no menu: {e}")

    def __del__(self):
        """Fecha conexões ao destruir o objeto"""
        if hasattr(self, 'connection') and self.connection:
            self.connection.close()
            print("🔌 Conexão com o banco de dados fechada.")

def main():
    """Função principal"""
    print("🚀 Iniciando Sistema Q&A com SQL Server 2025...")
    
    try:
        qa_system = QASystem()
        qa_system.run_menu()
    
    except Exception as e:
        print(f"❌ Erro fatal ao inicializar: {e}")

if __name__ == "__main__":
    main()