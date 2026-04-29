import os
import re
import configparser
import argparse
import sys
from typing import List, Dict, Optional, Tuple
from openai import OpenAI, APIError, RateLimitError, APIConnectionError
import time

# 获取程序运行目录（兼容PyInstaller打包）
def get_app_dir() -> str:
    """获取应用程序所在目录"""
    if getattr(sys, 'frozen', False):
        # PyInstaller打包后的exe目录
        return os.path.dirname(os.path.abspath(sys.executable))
    else:
        # 开发模式下的脚本目录
        return os.path.dirname(os.path.abspath(__file__))

class ChatSummaryProcessor:
    """聊天记录总结处理器"""
    
    def __init__(self, config_path: str = None):
        """初始化处理器，加载配置"""
        # 默认配置文件路径（相对于程序目录）
        if config_path is None:
            app_dir = get_app_dir()
            config_path = os.path.join(app_dir, 'config.ini')
        self.config = self._load_config(config_path)
        self.client = self._init_client()
        self._init_parameters()
    
    def _load_config(self, config_path: str) -> configparser.ConfigParser:
        """加载配置文件"""
        config = configparser.ConfigParser()
        config.read(config_path, encoding='utf-8')
        return config
    
    def _init_client(self) -> OpenAI:
        """初始化OpenAI客户端"""
        return OpenAI(
            api_key=self.config['AI']['api_key'],
            base_url=self.config['AI']['url']
        )
    
    def _init_parameters(self):
        """初始化配置参数"""
        # AI配置
        self.model = self.config['AI']['model']
        self.temperature = float(self.config['AI'].get('temperature', 0.7))
        
        # 分析配置
        self.max_tokens = int(self.config['analysis']['max_tokens'])
        self.chunk_size = int(self.config['analysis']['chunk_size'])
        self.summary_size = int(self.config['analysis']['summary_size'])
        self.overlap_ratio = float(self.config['analysis']['overlap_ratio'])
        
        # 计算派生参数
        self.overlap = int(self.chunk_size * self.overlap_ratio)
        self.effective_chunk = self.chunk_size - self.overlap
    
    def _call_ai_with_retry(self, prompt: str, max_tokens: int = 2000, 
                           max_retries: int = 3, retry_delay: int = 5) -> Optional[str]:
        """带重试机制的AI调用"""
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "你是一个专业的聊天记录分析助手，擅长总结对话内容和分析人物关系。"},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=self.temperature
                )
                return response.choices[0].message.content.strip()
            except RateLimitError:
                print(f"  ⚠️  请求被限流，等待 {retry_delay} 秒后重试 ({attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
            except APIConnectionError:
                print(f"  ⚠️  网络连接失败，等待 {retry_delay} 秒后重试 ({attempt + 1}/{max_retries})")
                time.sleep(retry_delay)
            except APIError as e:
                print(f"  ❌  API错误: {e}")
                break
            except Exception as e:
                print(f"  ❌  未知错误: {e}")
                break
        
        print(f"  ❌  多次重试失败")
        return None
    
    def _parse_messages(self, content: str) -> List[str]:
        """解析消息，按空行分隔"""
        # 按空行分割，保留消息完整性
        message_blocks = re.split(r'\n\s*\n', content.strip())
        
        # 过滤掉纯空的块
        messages = []
        for block in message_blocks:
            block = block.strip()
            if block:
                messages.append(block)
        
        return messages
    
    def _count_messages(self, content: str) -> int:
        """统计消息条数（通过空行判断）"""
        return len(self._parse_messages(content))
    
    def _estimate_summary_tokens(self, message_count: int) -> int:
        """估算总结所需的token数"""
        if message_count <= self.chunk_size:
            return self.summary_size
        
        remaining = message_count - self.chunk_size
        additional_chunks = (remaining + self.effective_chunk - 1) // self.effective_chunk
        total_chunks = 1 + additional_chunks
        
        return total_chunks * self.summary_size
    
    def _calculate_splits_needed(self, message_count: int) -> Tuple[int, int]:
        """计算需要切割的份数和每份消息数"""
        estimated_tokens = self._estimate_summary_tokens(message_count)
        
        if estimated_tokens <= self.max_tokens:
            return 1, message_count
        
        # 计算每份最大消息数（预留20%余量）
        max_messages_per_split = int((self.max_tokens / self.summary_size) * self.chunk_size * 0.8)
        max_messages_per_split = max(max_messages_per_split, self.chunk_size)
        
        num_splits = (message_count + max_messages_per_split - 1) // max_messages_per_split
        
        return num_splits, max_messages_per_split
    
    def _split_file(self, file_path: str, max_messages_per_split: int) -> List[str]:
        """将文件按消息条数切割"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        messages = self._parse_messages(content)
        splits = []
        base_name = os.path.splitext(file_path)[0]
        
        for i in range(0, len(messages), max_messages_per_split):
            chunk_messages = messages[i:i + max_messages_per_split]
            split_name = f"{base_name}_part{i // max_messages_per_split + 1}.txt"
            
            # 用空行连接消息，保持原始格式
            with open(split_name, 'w', encoding='utf-8') as f:
                f.write('\n\n'.join(chunk_messages))
                f.write('\n')  # 文件末尾换行
            
            splits.append(split_name)
            print(f"      创建切割文件: {os.path.basename(split_name)} ({len(chunk_messages)}条消息)")
        
        return splits
    
    def _chunk_by_messages(self, content: str) -> List[str]:
        """将文本按消息条数分块（通过空行判断消息边界）"""
        messages = self._parse_messages(content)
        
        chunks = []
        i = 0
        
        while i < len(messages):
            end = min(i + self.chunk_size, len(messages))
            chunk = '\n\n'.join(messages[i:end])
            chunks.append(chunk)
            
            if end >= len(messages):
                break
            
            i = end - self.overlap
        
        return chunks
    
    def _summarize_chunk(self, chunk: str, chunk_num: int, total_chunks: int) -> Optional[str]:
        """对单个分块进行总结"""
        prompt = f"""请对以下聊天记录片段进行总结，要求：
1. 使用markdown格式输出
2. 提取时间、关键信息、对话要点和重要事件
3. 保持简洁明了，突出重点

聊天记录片段 ({chunk_num}/{total_chunks}):
{chunk}
"""
        return self._call_ai_with_retry(prompt, max_tokens=self.summary_size)
    
    def _analyze_summary(self, summary_content: str) -> Optional[str]:
        """对总结内容进行深度分析"""
        prompt = f"""请对以下聊天记录总结进行深度分析，要求：
1. 事件进展分析：梳理整个对话中的事件发展脉络和关键节点，按时间顺序描述
2. 双方关系分析：评估对话双方的关系类型（如朋友、同事、恋人等）、亲密度和互动模式
3. 人物性格分析：根据对话内容推断主要人物的性格特点、沟通风格和行为模式
4. 使用markdown格式输出，分点清晰，分析深入

聊天记录总结：
{summary_content}
"""
        return self._call_ai_with_retry(prompt, max_tokens=self.max_tokens // 2)
    
    def _process_single_file(self, file_path: str) -> str:
        """处理单个文件并返回汇总文件路径"""
        print(f"\n    --- 处理文件: {os.path.basename(file_path)} ---")
        
        # 获取文件所在目录
        file_dir = os.path.dirname(file_path)
        if not file_dir:
            file_dir = get_app_dir()
        
        # 读取文件
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 解析消息
        messages = self._parse_messages(content)
        
        # 分块处理
        chunks = self._chunk_by_messages(content)
        print(f"    消息条数: {len(messages)}")
        print(f"    消息分块: {len(chunks)} 个")
        
        # 生成汇总文件名（确保输出到原始文件所在目录）
        base_name = os.path.splitext(file_path)[0]
        if '_part' in base_name:
            original_base = base_name.rsplit('_part', 1)[0]
            part_num = base_name.split('_part')[-1]
            summary_file = f"{original_base}_聊天记录汇总_part{part_num}.md"
        else:
            summary_file = f"{base_name}_聊天记录汇总.md"
        
        # 写入文件头
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"# {os.path.basename(base_name)} 聊天记录汇总\n\n")
            f.write(f"> 原始文件: {os.path.basename(file_path)}\n")
            f.write(f"> 消息条数: {self._count_messages(content)}\n")
            f.write(f"> 分块数量: {len(chunks)}\n\n")
        
        # 处理每个分块
        success_count = 0
        for i, chunk in enumerate(chunks, 1):
            print(f"    正在处理分块 {i}/{len(chunks)}...", end=' ')
            
            summary = self._summarize_chunk(chunk, i, len(chunks))
            
            if summary:
                with open(summary_file, 'a', encoding='utf-8') as f:
                    f.write(f"## 分块 {i} 总结\n\n")
                    f.write(summary)
                    f.write("\n\n---\n\n")
                print("✓")
                success_count += 1
            else:
                print("✗")
        
        # 深度分析
        print("    正在进行深度分析...", end=' ')
        with open(summary_file, 'r', encoding='utf-8') as f:
            summary_content = f.read()
        
        analysis = self._analyze_summary(summary_content)
        
        if analysis:
            with open(summary_file, 'a', encoding='utf-8') as f:
                f.write("## 深度分析\n\n")
                f.write(analysis)
                f.write("\n")
            print("✓")
        else:
            print("✗")
        
        print(f"    处理完成，结果已保存到: {os.path.basename(summary_file)}")
        return summary_file
    
    def process_file(self, file_path: str) -> List[str]:
        """处理单个txt文件，返回生成的汇总文件列表"""
        # 获取文件的绝对路径
        file_path = os.path.abspath(file_path)
        
        print(f"\n=== 开始处理: {os.path.basename(file_path)} ===")
        
        # 读取文件内容
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 统计和估算
        message_count = self._count_messages(content)
        estimated_tokens = self._estimate_summary_tokens(message_count)
        
        print(f"  消息条数: {message_count}")
        print(f"  估算总结token数: {estimated_tokens}")
        print(f"  模型最大上下文: {self.max_tokens}")
        
        # 判断是否需要切割
        summary_files = []
        
        if estimated_tokens > self.max_tokens:
            print(f"  ⚠️  需要切割（token超限）")
            num_splits, max_messages = self._calculate_splits_needed(message_count)
            print(f"  计划切割为 {num_splits} 份，每份约 {max_messages} 条消息")
            
            # 执行切割（临时文件放在原始文件所在目录）
            split_files = self._split_file(file_path, max_messages)
            
            # 处理切割文件
            for split_file in split_files:
                summary_file = self._process_single_file(split_file)
                summary_files.append(summary_file)
            
            # 清理临时文件
            for split_file in split_files:
                os.remove(split_file)
                print(f"  删除临时文件: {os.path.basename(split_file)}")
        else:
            print(f"  ✓ 无需切割")
            summary_file = self._process_single_file(file_path)
            summary_files.append(summary_file)
        
        print(f"=== {os.path.basename(file_path)} 处理完成 ===")
        return summary_files
    
    def get_txt_files(self, directory: str = None) -> List[str]:
        """获取目录下所有txt文件（排除requirements.txt）
        
        Args:
            directory: 搜索目录，默认为程序所在目录
        
        Returns:
            txt文件路径列表（绝对路径）
        """
        if directory is None:
            directory = get_app_dir()
        
        txt_files = []
        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            if file.endswith('.txt') and os.path.isfile(file_path):
                # 排除requirements.txt
                if file.lower() != 'requirements.txt':
                    txt_files.append(file_path)
        return sorted(txt_files)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='聊天记录整理总结程序')
    parser.add_argument('--file', type=str, help='指定单个txt文件处理')
    parser.add_argument('--all', action='store_true', help='处理所有txt文件')
    args = parser.parse_args()
    
    # 获取程序目录
    app_dir = get_app_dir()
    
    try:
        # 初始化处理器
        processor = ChatSummaryProcessor()
        
        print("=== 聊天记录整理总结程序 ===")
        print(f"程序目录: {app_dir}")
        print(f"配置参数:")
        print(f"  - 模型: {processor.model}")
        print(f"  - 最大上下文: {processor.max_tokens:,} tokens")
        print(f"  - 单次处理消息数: {processor.chunk_size} 条")
        print(f"  - 单次总结token: {processor.summary_size}")
        print(f"  - 分块重叠比例: {processor.overlap_ratio * 100:.0f}%")
        print()
        
        # 获取文件列表
        txt_files = processor.get_txt_files(app_dir)
        
        if not txt_files:
            print("❌ 未找到任何聊天记录txt文件")
            return
        
        # 确定要处理的文件
        files_to_process = []
        if args.file:
            # 支持相对路径和绝对路径
            target_file = args.file
            if not os.path.isabs(target_file):
                target_file = os.path.join(app_dir, target_file)
            
            if target_file in txt_files:
                files_to_process = [target_file]
            else:
                print(f"❌ 文件 {args.file} 不存在")
                return
        elif args.all:
            files_to_process = txt_files
        else:
            # 交互式选择
            print(f"找到 {len(txt_files)} 个聊天记录文件:")
            for i, file in enumerate(txt_files, 1):
                print(f"  {i}. {os.path.basename(file)}")
            print()
            
            while True:
                choice = input("请输入要处理的文件序号（多个用逗号分隔，或输入 'all' 处理全部）: ")
                if choice.lower() == 'all':
                    files_to_process = txt_files
                    break
                
                try:
                    indices = [int(x.strip()) - 1 for x in choice.split(',')]
                    files_to_process = [txt_files[i] for i in indices if 0 <= i < len(txt_files)]
                    if files_to_process:
                        break
                    print("❌ 无效的序号")
                except ValueError:
                    print("❌ 请输入有效的序号")
        
        # 处理文件
        print(f"\n即将处理 {len(files_to_process)} 个文件")
        for file in files_to_process:
            processor.process_file(file)
        
        print("\n=== 所有文件处理完成 ===")
        
    except Exception as e:
        print(f"\n❌ 程序运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        # 按任意键退出
        print("\n按任意键退出程序...")
        try:
            # 兼容Python 2和3
            input("")
        except EOFError:
            pass

if __name__ == "__main__":
    main()