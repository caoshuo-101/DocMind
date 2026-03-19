import hashlib
import os.path

from datetime import datetime

import dotenv
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config_data as config
from langchain_chroma import Chroma

# 环境配置
dotenv.load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")


def check_md5(md5_str :str):
    """检查传入的md5字符串是否已经被处理过
        return False表示未处理过， True表示处理过了
    """
    if not os.path.exists(config.md5_path):
        # 进入if表示文件不存在，
        open(config.md5_path,'w',encoding='utf-8').close()
        return False
    else:
        for line in open(config.md5_path,'r',encoding='utf-8'):
            line = line.strip()     # 处理空格和回车
            if line == md5_str:
                return True

def save_md5(md5_str :str):
    """将传入的md5字符串，记录到文件内保存"""
    with open(config.md5_path,'a',encoding='utf-8') as f:
        f.write(md5_str + '\n')


def get_string_md5(input_str :str, encoding='utf-8'):
    """将传入的字符串转换成md5字符串"""

    # 将字符串转换成bytes字节数组
    str_bytes = input_str.encode(encoding=encoding)

    # 创建md5对象
    md5_obj = hashlib.md5()     #得到md5对象
    md5_obj.update(str_bytes)      #更新内容（传入即将要转换的字节数组）
    md5_hex  = md5_obj.hexdigest()      # 得到md5的十六进制字符串

    return md5_hex

class KnowledgeBaseService(object):
    def __init__(self):
        # 如果文件存在就跳过
        os.makedirs(config.persist_directory, exist_ok=True)

        self.chroma = Chroma(
            collection_name=config.collection_name,     # 数据库表名
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            persist_directory=config.persist_directory      # 数据库本地存储文件夹
        )  # 向量存储的实例Chroma向量库对象

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,   # 分割后文本的最大长度
            chunk_overlap=config.chunk_overlap,     # 连续文本段之间的字符重叠数量
            separators=config.separators    # 自然段落划分的符号
        )     # 文本分割器对象

    def uploader_by_str(self,data:str,filename):
        """将传入的字符串进行向量化，存入向量数据库中"""
        # 先得到传入字符串的md5值(md5值都是32为16进制，所以先转化成16进制)
        md5_hex = get_string_md5(data)

        if check_md5(md5_hex):
            return "【跳过】内容已经存在知识库中"

        # 如果传入的data的最大长度超过最低分割长度才会进行分割
        if len(data) > config.max_split_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        metadata = {
            "source":filename,
            "create_time":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator":"小曹"
        }

        # 加载到向量库里
        self.chroma.add_texts(
            knowledge_chunks,
            metadata=[metadata for _ in knowledge_chunks],
        )

        save_md5(md5_hex)

        return  "[成功]内容以成功写入向量库"


if __name__ == '__main__':
    service = KnowledgeBaseService()
    r = service.uploader_by_str("周杰伦","testfile")
    print(r)