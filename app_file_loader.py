import os
import time

import dotenv
import streamlit as st
from knowledge_base import KnowledgeBaseService
import dotenv

dotenv.load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")



# 大标题
st.title("知识库更新服务")

# 上传功能
uploader_file = st.file_uploader(
    "请上传TXT文件",
    type="txt",
    accept_multiple_files=False,    # False表示一次仅接受一个文件上传
)

if "service" not in st.session_state:
    st.session_state["service"] = KnowledgeBaseService()

if uploader_file is not None:
    # 提取文件信息
    file_name = uploader_file.name
    file_type = uploader_file.type
    file_size = uploader_file.size

    st.subheader(f"文件名：{file_name}")
    st.write(f"格式：{file_type}|大小{file_size:.2f}KB")

    text = uploader_file.getvalue().decode("utf-8")

    with st.spinner("载入知识库中"):
        time.sleep(1)
        result = st.session_state["service"].uploader_by_str(text,file_name)
        st.write(result)