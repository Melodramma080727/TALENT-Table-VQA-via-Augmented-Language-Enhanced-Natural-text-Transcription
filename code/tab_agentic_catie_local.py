import asyncio
import base64
import io
import os
import time

import jinja2
import polars as pl
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from PIL import Image

load_dotenv()

# model configuration
model = "agentic"
l_model1 = "qwen2.5-7b"
l_model2 = "qwen2.5-3b-instruct"
l_model3 = "qwen2.5-1.5b-instruct"
l_model4 = "qwen2.5-0.5b-instruct"
l_model5 = "qwen3-8b"
l_model6 = "qwen3-4b"
l_model7 = "qwen3-1.7b"
l_model8 = "qwen3-0.6b"
vl_model1 = "qwen2.5-vl-7b"
vl_model2 = "qwen2.5-vl-3b-instruct"


l_model = l_model1  # Choose the large model for reasoning
vl_model = vl_model1  # Choose the visual model for table understanding


base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# base_url = "http://192.168.6.36:53698/v1"
# client = AsyncOpenAI(
#     api_key="sk-f41ad2c9c0ee48e1a248abcab017942b",
#     base_url=base_url,
#     timeout=120,  # Set a timeout for the requests
# )
vl_base_url = "http://192.168.6.36:53696/v1"
base_url = "http://192.168.6.36:53698/v1"

vl_client = AsyncOpenAI(
    api_key="emma-afa1be76ea27863b3dd72c4eb0f047b8",
    base_url=vl_base_url,
    timeout=120,  # Set a timeout for the requests
)
client = AsyncOpenAI(
    api_key="emma-afa1be76ea27863b3dd72c4eb0f047b8",
    base_url=base_url,
    timeout=120,  # Set a timeout for the requests
)


batch_folder = f"{model}_results_catie"

# 数据集选择
DATASET_SOURCE = "catie_local"  # 可选: "original", "catie_online" 或 "catie_local"
CATIE_LOCAL_FOLDER = (
    "/home/chenxueliang/sapiensai/VQA-cmarkea-table-vqa-clean"  # 本地数据集文件夹路径
)


# 原始数据集加载函数
def load_original_dataset():
    splits = {
        "fintabnetqa": "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
        "vtabfact": "vtabfact-00000-of-00001-ecd1dbae37761ddd.parquet",
        "vwtq": "vwtq-00000-of-00001-764eb826ab450a91.parquet",
        "vwtq_syn": "vwtq_syn-00000-of-00001-2daaa7285aca2c1d.parquet",
    }

    # Initialize the list to store dataframes
    df_list = []

    # Loop through the splits dictionary and process each file
    for name, split_file in splits.items():
        # Read the parquet file
        df = pl.read_parquet("data/" + split_file)
        print(f"Loaded {name}: {len(df)} samples")

        # If it's the "vwtq_syn" dataset, modify the "qa_id" column
        if name == "vwtq_syn":
            df = df.with_columns(
                (pl.col("qa_id").cast(str) + "_syn").alias(
                    "qa_id"
                )  # Add "_syn" to qa_id
            )

        # Append the processed dataframe to the list
        df_list.append(df)

    # Concatenate all dataframes into one
    df = pl.concat(df_list)
    print(f"Total samples in original dataset: {len(df)}")
    return df


# 从在线Hugging Face加载CATIE数据集（需要datasets库）
def load_catie_dataset_online(split="test", max_samples=None):
    try:
        from datasets import load_dataset

        print(
            f"Loading CATIE-AQ/VQA-cmarkea-table-vqa-clean dataset online ({split} split)..."
        )

        # 如果指定了最大样本数，则只加载部分数据
        if max_samples:
            dataset = load_dataset(
                "CATIE-AQ/VQA-cmarkea-table-vqa-clean", split=f"{split}[:{max_samples}]"
            )
        else:
            dataset = load_dataset("CATIE-AQ/VQA-cmarkea-table-vqa-clean", split=split)

        print(f"Loaded {len(dataset)} samples from CATIE dataset online")

        # 转换为与原始代码兼容的格式
        rows = []
        for i, item in enumerate(dataset):
            # 将PIL图像转换为bytes
            img = item["image"]
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format="JPEG")
            img_bytes = img_byte_arr.getvalue()

            # 创建与原始数据集兼容的行
            row = {
                "qa_id": f"catie_{split}_{i}",  # 创建唯一ID
                "question": item["question"],
                "image": {"bytes": img_bytes},  # 与原始数据集格式兼容
                "gt": item["answer"],  # 原始代码中使用gt作为答案字段
                "dataset": item.get("dataset", "catie"),  # 添加数据集来源
            }
            rows.append(row)

        # 转换为polars DataFrame
        df = pl.DataFrame(rows)
        return df
    except ImportError:
        print(
            "Error: datasets library not installed. Please install it with 'pip install datasets'"
        )
        return None
    except Exception as e:
        print(f"Error loading online dataset: {e}")
        return None


# 从本地文件夹加载CATIE数据集
def load_catie_dataset_local(folder_path, split="train", idx=1, max_samples=None):
    print(
        f"Loading CATIE-AQ/VQA-cmarkea-table-vqa-clean dataset from local folder ({split} split)..."
    )

    try:
        # 根据split选择加载测试集或训练集
        if split == "test":
            file_path = os.path.join(folder_path, "test-00000-of-00001.parquet")
            if not os.path.exists(file_path):
                print(f"Error: Test file not found at {file_path}")
                return None
            df = pl.read_parquet(file_path)
        elif split == "train":
            train_files = [f"train-{idx:05d}-of-00013.parquet"]
            if not train_files:
                print(f"Error: No training files found in {folder_path}")
                return None

            train_files.sort()  # 确保文件按顺序排列

            # 加载所有训练文件
            df_list = []
            for file in train_files:
                file_path = os.path.join(folder_path, file)
                print(f"Loading {file_path}...")
                df_part = pl.read_parquet(file_path)
                df_list.append(df_part)

            # 合并所有数据帧
            df = pl.concat(df_list)

        # 如果指定了最大样本数，则只保留部分数据
        if max_samples and max_samples < len(df):
            df = df.head(max_samples)

        print(f"Loaded {len(df)} samples from local CATIE dataset")

        # 检查数据集结构
        print(f"Dataset columns: {df.columns}")

        # 转换为与原始代码兼容的格式
        rows = []
        for i, row in enumerate(df.iter_rows(named=True)):
            try:
                # 获取图像数据
                img_data = row.get("image")

                # 处理不同格式的图像数据
                if isinstance(img_data, dict) and "bytes" in img_data:
                    # 已经是bytes格式
                    img_bytes = img_data["bytes"]
                elif isinstance(img_data, bytes):
                    # 直接是bytes
                    img_bytes = img_data
                elif hasattr(img_data, "convert"):
                    # PIL图像对象
                    img_byte_arr = io.BytesIO()
                    img_data.save(img_byte_arr, format="JPEG")
                    img_bytes = img_byte_arr.getvalue()
                else:
                    # 尝试从文件路径加载
                    try:
                        img_path = str(img_data)
                        if os.path.exists(img_path):
                            with open(img_path, "rb") as f:
                                img_bytes = f.read()
                        else:
                            print(f"Skipping row {i}: image path not found: {img_path}")
                            continue
                    except:
                        print(
                            f"Skipping row {i}: unsupported image format: {type(img_data)}"
                        )
                        continue

                # 创建与原始数据集兼容的行
                new_row = {
                    "qa_id": f"catie_{split}_{i}",  # 创建唯一ID
                    "question": row.get("question", ""),
                    "image": {"bytes": img_bytes},  # 与原始数据集格式兼容
                    "gt": row.get("answer", ""),  # 原始代码中使用gt作为答案字段
                    "dataset": row.get("dataset", "catie"),  # 添加数据集来源
                }
                rows.append(new_row)
            except Exception as e:
                print(f"Error processing row {i}: {e}")
                continue
        print(f"Preprocessed dataset: {len(rows)}")
        # 转换为polars DataFrame
        result_df = pl.DataFrame(rows)
        return result_df
    except Exception as e:
        print(f"Error loading local dataset: {e}")
        return None


# prompts
ocr_prompt = """
You are an expert in table. You will be given a table in the form of a picture. 
Your task is to output the table in a markdown format that can be easily read and understood by humans.
You should be careful about the structure of the table. This is very important to the user. Do not miss any details in the table.
You should be careful and be accurate about the boxheads and stubheads of the table and always include them in the markdown table.
If any cell in the table is empty, you should leave it empty in the markdown table. You should not make up any content.
Only output the table in markdown format, do not output any other content.
"""

desc_prompt = """
You are an expert in table. You will be given a table in the form of a picture.
Your task is to describe the content and structure of the table in details.
You should include any relevant table's details and context that may help the model understand the table. This is very important to the user.
"""

ans_system_prompt = """
You are an expert in table. Your task is to answer the question <query> based on the table and its description.
You will be given a table in markdown format <table> and a detailed description of the table <desc>.
You should include any relevant table's details and context that may help the model understand the query. This is very important to the user.
You should be careful about the boxheads and stubheads of the table which may help you to answer the query.
Always check the key facts of your answer, such as the units of the numbers, the meaning of the boxheads and stubheads, etc.
"""

ans_prompt = """
\n\n
<table>
{{ table }} \n
</table>
\n\n
<desc>
{{ desc }} \n
</desc>
\n\n
<query>
{{ query }} \n
</query>

Answer: <answer>
"""

tool_prompt = """## tools
You can use the following tools to help you answer the question:
1. If you need to do the counting, you can use 'get_count' tool to get the count of the items in a list. 
2. If you need to do the summation, you can use 'get_sum' tool to get the sum of the items in a list.
3. If you need to do the average, you can use 'get_avg' tool to get the average of the items in a list.
4. If you need to do the maximum, you can use 'get_max' tool to get the maximum of the items in a list.
5. If you need to do the minimum, you can use 'get_min' tool to get the minimum of the items in a list.
You should give the tool a Python list of items to operate on, and it will return the result.
You should only use these tools when you are sure that you need them to answer the question.
You should not use these tools if you can answer the question without them."""


# first get the ocr and desc results
async def get_ocr_and_desc(image_data):
    try:
        image = base64.b64encode(image_data).decode("utf-8")

        # get the ocr result
        ocr_result = await vl_client.chat.completions.create(
            model=vl_model1,
            messages=[
                {"role": "system", "content": ocr_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                        },
                    ],
                },
            ],
            temperature=0.1,
        )
        ocr_text = ocr_result.choices[0].message.content.strip()
        # get the desc result
        desc_result = await vl_client.chat.completions.create(
            model=vl_model1,
            messages=[
                {"role": "system", "content": desc_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                        },
                    ],
                },
            ],
            temperature=0.8,
        )
        desc_text = desc_result.choices[0].message.content.strip()
        return ocr_text, desc_text

    except Exception as e:
        print(f"Error in get_ocr_and_desc: {e}")
        return None, None


async def process_ans(row, ocr_text, desc_text):
    qa_id = row["qa_id"]
    question = row["question"]
    ground_truth = row.get("gt", "")
    # Prepare the ans prompt
    ans_template = jinja2.Template(ans_prompt)
    ans_query = ans_template.render(table=ocr_text, desc=desc_text, query=question)

    # Get the answer
    ans_result = await client.chat.completions.create(
        model=l_model1,
        messages=[
            {"role": "system", "content": ans_system_prompt},
            {"role": "user", "content": ans_query},
        ],
        temperature=0.1,
    )
    answer_text = ans_result.choices[0].message.content.strip()

    return {
        "qa_id": qa_id,
        "question": question,
        "ground_truth": ground_truth,
        "ocr_text": ocr_text,
        "desc_text": desc_text,
        "answer": answer_text,
        "is_timeout": False,  # Placeholder for timeout status
    }


async def main():
    results = []
    count = 0
    for idx in range(1, 13):
        # 根据选择加载不同的数据集
        if DATASET_SOURCE == "original":
            df = load_original_dataset()
            output_file = os.path.join(
                batch_folder, f"{l_model}_{vl_model}_results_original.parquet"
            )
        elif DATASET_SOURCE == "catie_local":
            df = load_catie_dataset_local(
                CATIE_LOCAL_FOLDER, split="train", idx=idx
            )  # 可以调整样本数量
            output_file = os.path.join(
                batch_folder,
                f"{l_model}_{vl_model}_results_catie_local_{idx:05d}.parquet",
            )

        print(f"Preprocessed dataset: {len(df)}")

        if df is None or len(df) == 0:
            print("Error: Failed to load dataset or dataset is empty")
            return

        # Create the batch folder if it doesn't exist
        if not os.path.exists(batch_folder):
            os.makedirs(batch_folder)

        # Process each row in the dataframe
        for i, row in enumerate(df.iter_rows(named=True)):
            qa_id = row["qa_id"]
            image_data = (
                row["image"]["bytes"]
                if "image" in row and "bytes" in row["image"]
                else None
            )
            question = row["question"]
            ground_truth = row.get("gt", "")

            if not image_data:
                print(f"Skipping qa_id {qa_id} due to missing image data.")
                continue

            try:
                print(f"Processing qa_id {qa_id}....", end="")
                ocr_text, desc_text = await get_ocr_and_desc(image_data)
                if ocr_text is None or desc_text is None:
                    print(f"Skipping qa_id {qa_id} due to OCR/Desc error.")
                    results.append(
                        {
                            "qa_id": qa_id,
                            "question": question,
                            "ground_truth": ground_truth,
                            "ocr_text": "",
                            "desc_text": "",
                            "answer": "",
                            "is_correct": False,
                            "is_timeout": True,  # Mark as timeout if OCR/Desc failed
                        }
                    )
                    continue
                result = await process_ans(row, ocr_text, desc_text)

                is_correct = (
                    ground_truth.lower() in result["answer"].lower()
                    if ground_truth
                    else False
                )
                result["is_correct"] = is_correct

                results.append(result)

                print(f"Processed qa_id {qa_id}")
                if not is_correct:
                    print(f"Answer: {result['answer']}, Ground Truth: {ground_truth}")
                else:
                    count += 1

                # Append to parquet file every 10 results
                if (i + 1) % 10 == 0:
                    combined_df = pl.DataFrame(results)
                    combined_df.write_parquet(output_file)
                    print(f"Saved {len(results)} results to {output_file}")
            except Exception as e:
                print(f"Error processing qa_id {qa_id}: {e}")

        # Save any remaining results
        if results:
            combined_df = pl.DataFrame(results)
            combined_df.write_parquet(output_file)
            print(f"Appended final {len(results)} results to {output_file}")

        print(f"Processed {count} correct answers out of {i+1} total rows processed")


if __name__ == "__main__":
    asyncio.run(main())


def load_list_from_string(s):
    if isinstance(s, str):
        s = s.strip()
        if s.startswith("[") and s.endswith("]"):
            return eval(s)
        return [x.strip() for x in s.split(",") if x.strip()]
    else:
        return []


def get_count(s):
    s = load_list_from_string(s)
    return len(s)


def get_sum(s):
    s = load_list_from_string(s)
    if not all(isinstance(x, (int, float)) for x in s):
        raise ValueError("All items in the list must be numbers.")
    return sum(s) if s else 0


def get_avg(s):
    s = load_list_from_string(s)
    if not s:
        return 0
    if not all(isinstance(x, (int, float)) for x in s):
        raise ValueError("All items in the list must be numbers.")
    return sum(s) / len(s)


def get_max(s):
    s = load_list_from_string(s)
    if not s:
        return None
    if not all(isinstance(x, (int, float)) for x in s):
        raise ValueError("All items in the list must be numbers.")
    return max(s)


def get_min(s):
    s = load_list_from_string(s)
    if not s:
        return None
    if not all(isinstance(x, (int, float)) for x in s):
        raise ValueError("All items in the list must be numbers.")
    return min(s)


# Register the custom functions with the client


tools = [
    {
        "type": "function",
        "function": {
            "name": "get_count",
            "description": "当你想知道某个列表中元素的数量时非常有用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "s": {
                        "type": "string",
                        "description": "一个字符串，代表Python列表元素，比如['apple', 'banana', 'orange']。",
                    }
                },
                "required": ["s"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sum",
            "description": "当你想知道某个列表中所有元素的总和时非常有用。",
            "parameters": {
                "properties": {
                    "s": {
                        "type": "list",
                        "description": "一个字符串，代表Python列表元素，比如['apple', 'banana', 'orange']。",
                    }
                },
                "required": ["s"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_avg",
            "description": "当你想知道某个列表中所有元素的平均值时非常有用。",
            "parameters": {
                "properties": {
                    "s": {
                        "type": "list",
                        "description": "一个字符串，代表Python列表元素，比如['apple', 'banana', 'orange']。",
                    }
                },
                "required": ["s"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_max",
            "description": "当你想知道某个列表中所有元素的最大值时非常有用。",
            "parameters": {
                "properties": {
                    "s": {
                        "type": "list",
                        "description": "一个字符串，代表Python列表元素，比如['apple', 'banana', 'orange']。",
                    }
                },
                "required": ["s"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_min",
            "description": "当你想知道某个列表中所有元素的最小值时非常有用。",
            "parameters": {
                "properties": {
                    "s": {
                        "type": "list",
                        "description": "一个字符串，代表Python列表元素，比如['apple', 'banana', 'orange']。",
                    }
                },
                "required": ["s"],
            },
        },
    },
]
tool_name = [tool["function"]["name"] for tool in tools]
print(f"创建了{len(tools)}个工具，为：{tool_name}\n")
