import os
import requests
import uuid
from rich.console import Console
from rich.panel import Panel
from langchain_gigachat.chat_models import GigaChat
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from pathlib import Path
from langchain.agents import create_agent  # Исправленный импорт
from langgraph.checkpoint.memory import MemorySaver
from typing import Dict, Any
from root.simple_assistant.prompts import system_prompt


# Определяем правильный путь к .env файлу
current_dir = Path(__file__).parent  # папка source
project_root = current_dir.parent  # папка simple_assistant
env_path = project_root / "config" / "demo_env.env"

console = Console()
load_dotenv(env_path)
# Получаем и очищаем credentials
credentials = os.getenv("GIGACHAT_CREDENTIALS")

url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
payload = {'scope': 'GIGACHAT_API_PERS'}
headers = {
    'Content-Type': 'application/x-www-form-urlencoded',
    'Accept': 'application/json',
    'RqUID': str(uuid.uuid4()),
    'Authorization': f'Basic {credentials}'
    }

# Получаем Access Token...

response = requests.post(url, headers=headers, data=payload, verify=False)
token_data = response.json()
access_token = token_data.get('access_token')

scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
model_name = os.getenv("GIGACHAT_MODEL", "GigaChat")
base_url = os.getenv("GIGACHAT_BASE_URL", "https://gigachat.devices.sberbank.ru/api/v1")

console.print(f"🛠 Настройки модели:")
console.print(f"   Модель: {model_name}")
console.print(f"   Scope: {scope}")
console.print(f"   Base URL: {base_url}")

model = GigaChat(
        access_token=access_token,
        scope=scope,
        model=model_name,
        base_url=base_url,
        verify_ssl_certs=False,
        profanity_check=False,
        timeout=600,
        top_p=0.3,
        temperature=0.1,
        max_tokens=6000
        )
checkpointer = MemorySaver()
agent = create_agent(
        model=model,
        tools=[],  # Убедитесь, что tools определены или оставьте пустым
        system_prompt=system_prompt,  # Подключаем системный контекст
        checkpointer=checkpointer  # Добавляем объект из библиотеки LangGraph для сохранения памяти агента
        )


def chat(thread_id: str):  # Добавлено: определение функции chat
    """Функция для отправки сообщения агенту"""

    # Правильный формат входных данных для агента
    input_data: Dict[str, Any] = {
        "messages": [HumanMessage(content="Я ИТ-архитектор. Какие курсы мне подойдут? ответь 1 словом")]}

    # Конфигурация для вызова агента
    config: Dict[str, Any] = {"configurable": {"thread_id": thread_id}}

    # Вызываем агента с правильной структурой
    response = agent.invoke(input=input_data, config=config)

    # Извлекаем ответ
    if "messages" in response and len(response["messages"]) > 0:
        last_message = response["messages"][-1]
        if hasattr(last_message, 'content'):
            answer = last_message.content
        else:
            answer = str(last_message)
    else:
        answer = "Ответ не получен"

    console.print("Ответ консультанта:", answer)

    # Красивый вывод ответа
    console.print(Panel(
        answer,
        title="🤖 Ответ от GigaChat",
        style="green",
        padding=(1, 2)
    ))


def interactive_chat(thread_id: str):
    """Интерактивный режим чата"""
    console.print(Panel("🚀 Запущен интерактивный режим чата. Для выхода введите 'выход' или 'exit'", style="blue"))

    while True:
        try:
            user_input = console.input("\n💬 Ваш вопрос: ").strip()

            if user_input.lower() in ['выход', 'exit', 'quit']:
                console.print("👋 До свидания!")
                break

            if not user_input:
                continue

            # Здесь можно добавить логику для отправки сообщений в существующий чат
            console.print(Panel(f"📝 Ваш вопрос: {user_input}", style="yellow"))
            console.print("🔄 Отправка запроса...")

            # Для демонстрации просто вызываем chat с новым thread_id
            chat(f"{thread_id}_{uuid.uuid4().hex[:8]}")

        except KeyboardInterrupt:
            console.print("\n👋 До свидания!")
            break
        except Exception as e:
            console.print(Panel(f"❌ Ошибка: {e}", style="red"))


def main():
    """Основная функция"""
    console.print(Panel("🤖 Консультант по курсам для ИТ-архитекторов", style="bold blue"))

    # Одиночный тестовый запрос
   # chat('SberAX_consultant')  # Исправлено: передаем строку вместо неопределенной переменной

    # Опционально: интерактивный режим
    interactive_chat('SberAX_consultant')


if __name__ == "__main__":
    main()