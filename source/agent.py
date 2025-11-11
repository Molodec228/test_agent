import os
import requests
import uuid
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from langchain_gigachat.chat_models import GigaChat
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from pathlib import Path
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from typing import Dict, Any
console = Console()
try:
    from prompts import system_prompt
except ImportError:
    # Fallback если не работает относительный импорт
    system_prompt = """
    Ты - профессиональный консультант по обучению и курсам для ИТ-специалистов.
    Отвечай на вопросы вежливо и по делу, помогай подбирать курсы.
    """

# Определяем правильный путь к .env файлу
current_dir = Path(__file__).parent
project_root = current_dir.parent
env_path = project_root / "config" / "demo_env.env"


# ✅ ЗАГРУЖАЕМ .env ФАЙЛ
console.print(f"📁 Путь к .env файлу: {env_path}")
if env_path.exists():
    load_dotenv(env_path)
    console.print(Panel("✅ .env файл успешно загружен", style="green"))
else:
    console.print(Panel(f"❌ Файл .env не найден: {env_path}", style="red"))
    exit(1)

def clean_env_value(value):
    """Очищает значение от кавычек и лишних пробелов"""
    if value:
        value = value.strip().strip('"').strip("'")
    return value

def get_access_token():
    """
    Получение Access Token для GigaChat API
    """
    credentials = clean_env_value(os.getenv("GIGACHAT_CREDENTIALS"))

    if not credentials:
        console.print(Panel("❌ GIGACHAT_CREDENTIALS не найден", style="red"))
        return None

    console.print(f"🔑 Используем credentials: {credentials[:10]}...")

    url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    payload = {'scope': 'GIGACHAT_API_PERS'}
    headers = {
        'Content-Type': 'application/x-www-form-urlencoded',
        'Accept': 'application/json',
        'RqUID': str(uuid.uuid4()),
        'Authorization': f'Basic {credentials}'
    }

    console.print("🔐 Получаем Access Token...")

    try:
        response = requests.post(url, headers=headers, data=payload, verify=False)

        if response.status_code == 200:
            token_data = response.json()
            access_token = token_data.get('access_token')
            if access_token:
                console.print(Panel("✅ Access Token успешно получен", style="green"))
                return access_token
            else:
                console.print(Panel("❌ Access Token не найден в ответе", style="red"))
        else:
            console.print(Panel(f"❌ Ошибка получения токена: {response.status_code}\n{response.text}", style="red"))

    except Exception as e:
        console.print(Panel(f"❌ Ошибка: {e}", style="red"))

    return None

def initialize_agent():
    """
    Инициализирует модель и агента
    """
    access_token = get_access_token()
    if not access_token:
        console.print(Panel("❌ Не удалось получить Access Token", style="red"))
        return None

    # Получаем и очищаем настройки
    scope = clean_env_value(os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"))
    model_name = clean_env_value(os.getenv("GIGACHAT_MODEL", "GigaChat"))
    base_url = clean_env_value(os.getenv("GIGACHAT_BASE_URL", "https://gigachat.devices.sberbank.ru/api/v1"))

    # Убираем слеш в конце base_url если есть
    if base_url.endswith('/'):
        base_url = base_url[:-1]

    console.print(f"🛠 Настройки модели:")
    console.print(f"   Модель: {model_name}")
    console.print(f"   Scope: {scope}")
    console.print(f"   Base URL: {base_url}")

    try:
        # Создаем модель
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

        # Создаем агента
        agent = create_agent(
            model=model,
            tools=[],
            system_prompt=system_prompt,
            checkpointer=MemorySaver()
        )

        console.print(Panel("✅ Модель и агент успешно инициализированы", style="green"))
        return agent

    except Exception as e:
        console.print(Panel(f"❌ Ошибка инициализации агента: {e}", style="red"))
        return None