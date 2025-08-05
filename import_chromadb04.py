import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np
import requests
import json
import os
from pathlib import Path

# Configurar diretório de persistência
PERSIST_DIRECTORY = "./chromadb_data"

# Criar diretório se não existir
Path(PERSIST_DIRECTORY).mkdir(exist_ok=True)

# Configurar o cliente ChromaDB com persistência
client = chromadb.PersistentClient(path=PERSIST_DIRECTORY)
collection = client.get_or_create_collection("qa_collection")

# Inicializar o modelo de embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Configuração do Ollama
OLLAMA_URL = "http://192.168.1.220:11434/api/generate"
OLLAMA_MODEL = "gemma3:12b"  # Ajuste para o modelo disponível

def query_ollama(prompt, max_tokens=500):
    """
    Consulta o modelo Ollama local
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "max_tokens": max_tokens
        }
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        return result.get("response", "Erro ao obter resposta do modelo.")
        
    except requests.exceptions.RequestException as e:
        return f"Erro na conexão com Ollama: {e}"
    except json.JSONDecodeError as e:
        return f"Erro ao decodificar resposta JSON: {e}"

def add_qa(question, answer):
    """
    Adiciona pergunta e resposta ao ChromaDB com verificação de duplicatas
    """
    try:
        # Verificar se a pergunta já existe (evitar duplicatas exatas)
        existing_results = search_similar_questions(question, top_k=1)
        if (existing_results['documents'] and 
            len(existing_results['documents'][0]) > 0 and
            existing_results['distances'][0][0] < 0.01):  # Praticamente idêntica
            print(f"⚠️ Pergunta similar já existe no banco, não adicionando duplicata.")
            return
        
        embedding = model.encode(question).tolist()
        # Usar timestamp para IDs únicos
        import time
        unique_id = f"qa_{int(time.time() * 1000000)}"
        
        collection.add(
            documents=[answer],
            embeddings=[embedding],
            metadatas=[{"question": question, "timestamp": time.time()}],
            ids=[unique_id]
        )
        print(f"✅ Pergunta salva no banco persistente: {question[:50]}...")
        
    except Exception as e:
        print(f"❌ Erro ao adicionar pergunta ao banco: {e}")

def get_database_info():
    """
    Retorna informações sobre o banco de dados persistente
    """
    try:
        count = collection.count()
        db_size = get_folder_size(PERSIST_DIRECTORY)
        return {
            'count': count,
            'db_size_mb': db_size,
            'persist_path': PERSIST_DIRECTORY
        }
    except Exception as e:
        print(f"❌ Erro ao obter informações do banco: {e}")
        return {'count': 0, 'db_size_mb': 0, 'persist_path': PERSIST_DIRECTORY}

def get_folder_size(folder_path):
    """
    Calcula o tamanho de uma pasta em MB
    """
    try:
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(folder_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                total_size += os.path.getsize(filepath)
        return round(total_size / (1024 * 1024), 2)  # Converter para MB
    except:
        return 0

def backup_database(backup_path=None):
    """
    Cria backup do banco de dados
    """
    try:
        if backup_path is None:
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"./backup_chromadb_{timestamp}"
        
        import shutil
        shutil.copytree(PERSIST_DIRECTORY, backup_path)
        print(f"✅ Backup criado em: {backup_path}")
        return backup_path
    except Exception as e:
        print(f"❌ Erro ao criar backup: {e}")
        return None

def search_similar_questions(new_question, top_k=3):
    """
    Busca perguntas semelhantes no ChromaDB
    """
    query_embedding = model.encode(new_question).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results

def answer_question(question, similarity_threshold=0.25):
    """
    Responde uma pergunta verificando primeiro no ChromaDB, depois no Ollama
    """
    print(f"🔍 Buscando no banco de dados...")
    
    # Buscar perguntas semelhantes no ChromaDB
    results = search_similar_questions(question, top_k=5)
    
    if results['documents'] and len(results['documents'][0]) > 0:
        distances = results.get('distances', [[]])[0]
        
        # Verificar se existe uma pergunta muito similar
        if distances and distances[0] < similarity_threshold:
            print("✅ Resposta encontrada no banco de dados!")
            best_answer = results['documents'][0][0]
            best_question = results['metadatas'][0][0]['question']
            print(f"📝 Pergunta similar encontrada: {best_question}")
            return best_answer
        
        # Se há perguntas relacionadas mas não muito similares
        elif distances and distances[0] < 0.6:
            print("🔍 Perguntas relacionadas encontradas no banco:")
            for i, (doc, meta, dist) in enumerate(zip(results['documents'][0][:3], 
                                                    results['metadatas'][0][:3], 
                                                    distances[:3])):
                print(f"   • {meta['question']} (similaridade: {1-dist:.2f})")
    
    # Se não encontrou resposta satisfatória no banco, consultar Ollama
    print("🤖 Consultando modelo Ollama para nova resposta...")
    
    # Construir contexto com perguntas relacionadas (se existirem)
    context = ""
    if results['documents'] and len(results['documents'][0]) > 0:
        context = "\n\nContexto de perguntas relacionadas no banco de dados:\n"
        for i, (doc, meta) in enumerate(zip(results['documents'][0][:2], results['metadatas'][0][:2])):
            context += f"- Pergunta: {meta['question']}\n  Resposta: {doc}\n\n"
    
    prompt = f"""Responda a seguinte pergunta de forma clara, objetiva e completa em português:

Pergunta: {question}
{context}
Sua resposta:"""
    
    answer = query_ollama(prompt)
    
    if answer and not answer.startswith("Erro"):
        # Adicionar a nova pergunta e resposta ao banco
        add_qa(question, answer)
        print("✅ Nova resposta gerada e salva no banco de dados!")
    else:
        print("❌ Erro ao gerar resposta no Ollama")
    
    return answer

def list_stored_questions():
    """
    Lista todas as perguntas armazenadas no ChromaDB
    """
    try:
        all_data = collection.get()
        if all_data['metadatas']:
            print("\n📚 Perguntas armazenadas no banco:")
            for i, meta in enumerate(all_data['metadatas']):
                print(f"{i+1}. {meta['question']}")
        else:
            print("Nenhuma pergunta armazenada ainda.")
    except Exception as e:
        print(f"Erro ao listar perguntas: {e}")

def interactive_qa_system():
    """
    Sistema interativo de perguntas e respostas com banco persistente
    """
    db_info = get_database_info()
    
    print("🚀 Sistema Q&A Interativo com ChromaDB Persistente e Ollama")
    print(f"📋 Modelo Ollama: {OLLAMA_MODEL}")
    print(f"💾 Banco de dados: {db_info['count']} perguntas ({db_info['db_size_mb']} MB)")
    print(f"📁 Localização: {db_info['persist_path']}")
    print("\n" + "="*60)
    print("💬 Digite suas perguntas (ou 'sair' para encerrar)")
    print("💡 Comandos especiais:")
    print("   - 'listar': mostra todas as perguntas armazenadas")
    print("   - 'stats': mostra estatísticas detalhadas do banco")
    print("   - 'backup': cria backup do banco de dados")
    print("   - 'limpar': limpa o banco de dados (com backup automático)")
    print("   - 'sair': encerra o programa")
    print("="*60)
    
    # Adicionar algumas perguntas iniciais apenas se o banco estiver completamente vazio
    if collection.count() == 0:
        print("\n📝 Banco vazio detectado. Inicializando com perguntas básicas...")
        add_qa("O que é aprendizado de máquina?", 
               "Aprendizado de máquina é uma área da inteligência artificial que permite que sistemas aprendam automaticamente a partir de dados, identificando padrões e fazendo previsões sem serem explicitamente programados para cada tarefa específica.")
        
        add_qa("O que é aprendizado profundo?", 
               "Aprendizado profundo é um subcampo do aprendizado de máquina que utiliza redes neurais artificiais com múltiplas camadas (profundas) para modelar e entender dados complexos, sendo especialmente eficaz em tarefas como reconhecimento de imagens e processamento de linguagem natural.")
        
        add_qa("O que é processamento de linguagem natural?", 
               "Processamento de linguagem natural (PLN) é uma área da inteligência artificial que foca na interação entre computadores e linguagem humana, permitindo que máquinas compreendam, interpretem e gerem texto de forma natural.")
        
        print(f"✅ {collection.count()} perguntas iniciais adicionadas ao banco persistente!")
    else:
        print(f"📚 Banco existente carregado com {collection.count()} perguntas!")
    
    while True:
        try:
            current_count = collection.count()
            print(f"\n📊 Banco atual: {current_count} perguntas armazenadas")
            user_input = input("\n❓ Sua pergunta: ").strip()
            
            if not user_input:
                print("⚠️ Por favor, digite uma pergunta válida.")
                continue
            
            # Comandos especiais
            if user_input.lower() == 'sair':
                print(f"\n💾 Sessão finalizada. {collection.count()} perguntas salvas no banco persistente.")
                print("👋 Encerrando o sistema. Até logo!")
                break
            
            elif user_input.lower() == 'listar':
                list_stored_questions()
                continue
            
            elif user_input.lower() == 'stats':
                show_stats()
                continue
            
            elif user_input.lower() == 'backup':
                backup_database()
                continue
            
            elif user_input.lower() == 'limpar':
                confirm = input("⚠️ Tem certeza que deseja limpar o banco? (um backup será criado automaticamente) (sim/não): ").lower()
                if confirm in ['sim', 's', 'yes', 'y']:
                    clear_database()
                else:
                    print("❌ Operação cancelada.")
                continue
            
            # Processar pergunta
            print("\n" + "-"*50)
            answer = answer_question(user_input)
            print(f"\n🤖 **Resposta:**")
            print(f"{answer}")
            print("-"*50)
            
        except KeyboardInterrupt:
            print(f"\n\n💾 Dados salvos automaticamente no banco persistente.")
            print("👋 Sistema interrompido pelo usuário. Até logo!")
            break
        except Exception as e:
            print(f"❌ Erro inesperado: {e}")
            print("🔄 Continuando...")

def show_stats():
    """
    Mostra estatísticas detalhadas do banco de dados persistente
    """
    try:
        db_info = get_database_info()
        count = db_info['count']
        
        print(f"\n📈 **Estatísticas do Banco Persistente:**")
        print(f"   📚 Total de perguntas: {count}")
        print(f"   💾 Tamanho do banco: {db_info['db_size_mb']} MB")
        print(f"   📁 Localização: {db_info['persist_path']}")
        
        if count > 0:
            all_data = collection.get()
            avg_answer_length = np.mean([len(doc) for doc in all_data['documents']])
            print(f"   📏 Tamanho médio das respostas: {avg_answer_length:.1f} caracteres")
            
            # Verificar se existem timestamps nos metadados
            if all_data['metadatas'] and 'timestamp' in all_data['metadatas'][0]:
                # Ordenar por timestamp (mais recentes primeiro)
                sorted_data = sorted(
                    zip(all_data['metadatas'], all_data['documents']), 
                    key=lambda x: x[0].get('timestamp', 0), 
                    reverse=True
                )
                recent_questions = sorted_data[:3]
                print(f"   🕒 Últimas perguntas adicionadas:")
                for i, (meta, doc) in enumerate(recent_questions, 1):
                    timestamp_str = ""
                    if 'timestamp' in meta:
                        import datetime
                        dt = datetime.datetime.fromtimestamp(meta['timestamp'])
                        timestamp_str = f" ({dt.strftime('%d/%m/%Y %H:%M')})"
                    print(f"      {i}. {meta['question'][:60]}...{timestamp_str}")
            else:
                # Fallback para dados sem timestamp
                recent_questions = all_data['metadatas'][-3:] if len(all_data['metadatas']) >= 3 else all_data['metadatas']
                print(f"   🕒 Últimas perguntas:")
                for i, meta in enumerate(recent_questions, 1):
                    print(f"      {i}. {meta['question'][:60]}...")
                    
    except Exception as e:
        print(f"❌ Erro ao obter estatísticas: {e}")

def clear_database():
    """
    Limpa o banco de dados ChromaDB persistente
    """
    try:
        global collection, client
        
        # Criar backup antes de limpar
        print("📦 Criando backup antes de limpar...")
        backup_path = backup_database()
        
        if backup_path:
            # Deletar a coleção
            try:
                client.delete_collection("qa_collection")
                print("✅ Coleção deletada com sucesso!")
            except:
                pass
            
            # Recriar a coleção
            collection = client.get_or_create_collection("qa_collection")
            print("✅ Banco de dados limpo com sucesso!")
            print(f"💾 Backup salvo em: {backup_path}")
        else:
            print("❌ Falha ao criar backup. Operação cancelada por segurança.")
            
    except Exception as e:
        print(f"❌ Erro ao limpar banco: {e}")

# Execução principal
if __name__ == "__main__":
    try:
        print(f"💾 Inicializando banco de dados persistente...")
        print(f"📁 Diretório: {PERSIST_DIRECTORY}")
        
        # Verificar se o Ollama está acessível
        test_response = requests.get("http://192.168.1.220:11434/api/tags", timeout=5)
        if test_response.status_code == 200:
            print("✅ Ollama conectado com sucesso!")
        else:
            print("⚠️ Ollama pode não estar funcionando corretamente")
    except:
        print("❌ Erro: Ollama não está acessível em http://localhost:11434")
        print("   Certifique-se de que o Ollama está rodando: 'ollama serve'")
        print("   E que o modelo está instalado: 'ollama pull gemma2:9b'")
        exit(1)
    
    interactive_qa_system()