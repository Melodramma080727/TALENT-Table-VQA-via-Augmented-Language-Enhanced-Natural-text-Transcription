import asyncio
import base64
import os
import time

import jinja2
import polars as pl
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI

load_dotenv()

# model configuration
model = "agentic_newdata_qwen_7b_vl7b"
l_model1 = "qwen2.5-7b"
l_model2 = "qwen2.5-3b"
l_model3 = "qwen2.5-1.5b-instruct"
l_model4 = "qwen2.5-0.5b-instruct"
l_model5 = "qwen3-8b"
l_model6 = "qwen3-4b"
l_model7 = "smollm3-3b"
l_model8 = "gemma3-4b"
l_model9 = "smolvlm2-2.2b"
l_model10 = "gemma3-4b"
l_model11 = "llama3.2-3b"
l_model12 = "minicpm-o-2.6"
vl_model1 = "qwen2.5-vl-7b"
vl_model2 = "qwen2.5-vl-3b"
vl_model3 = "smolvlm2-2.2b"
vl_model4 = "gemma3-4b"
vl_model5 = "minicpm-o-2.6"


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


batch_folder = f"{model}_results"

"""# Load all parquet files from data directory and filter by qa_ids
splits = {
    "fintabnetqa": "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
    "vtabfact": "vtabfact-00000-of-00001-ecd1dbae37761ddd.parquet",
    "vwtq": "vwtq-00000-of-00001-764eb826ab450a91.parquet",
    "vwtq_syn": "vwtq_syn-00000-of-00001-2daaa7285aca2c1d.parquet",
}

# Read and concatenate all split files into one dataframe
df_list = [pl.read_parquet("data/" + split_file) for split_file in splits.values()]
df = pl.concat(df_list)"""





def load_json_dataset(json_file='dataset.json'):
    print(f"Loading JSON dataset from {json_file}...")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Loaded {len(data)} items from JSON dataset")
    
    # 获取JSON数据集中需要的qa_id列表
    needed_qa_ids = set()
    for item in data:
        needed_qa_ids.add(item['qa_id'])
    
    print(f"Need to find images for {len(needed_qa_ids)} unique qa_ids")
    
    # 尝试从本地parquet文件加载，如果失败则从HuggingFace加载
    qa_id_to_image = {}
    splits = {
        "fintabnetqa": "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
        "vtabfact": "vtabfact-00000-of-00001-ecd1dbae37761ddd.parquet",
        "vwtq": "vwtq-00000-of-00001-764eb826ab450a91.parquet",
        "vwtq_syn": "vwtq_syn-00000-of-00001-2daaa7285aca2c1d.parquet",
    }
    
    # 首先尝试从本地文件加载
    local_files_available = True
    for split_name, split_file in splits.items():
        file_path = "data/" + split_file
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            print(f"Local file {file_path} not available or empty")
            local_files_available = False
            break
    
    if local_files_available:
        print("Loading from local parquet files...")
        for split_name, split_file in splits.items():
            try:
                print(f"Loading {split_name} from {split_file}...")
                df_split = pl.read_parquet("data/" + split_file)
                found_in_split = 0
                
                for row in df_split.iter_rows(named=True):
                    if row['qa_id'] in needed_qa_ids:
                        qa_id_to_image[row['qa_id']] = row['image']
                        found_in_split += 1
                
                print(f"Found {found_in_split} needed images in {split_name}")
                
                if len(qa_id_to_image) == len(needed_qa_ids):
                    print("Found all needed images, stopping early")
                    break
                    
            except Exception as e:
                print(f"Error loading {split_name}: {e}")
                local_files_available = False
                break
    
    # 如果本地文件不可用，从HuggingFace下载
    if not local_files_available:
        print("Loading from HuggingFace TableVQA-Bench dataset...")
        for split_name in splits.keys():
            try:
                print(f"Loading {split_name} from HuggingFace...")
                dataset = load_dataset('terryoo/TableVQA-Bench', split=split_name)
                found_in_split = 0
                for item in dataset:
                    if item['qa_id'] in needed_qa_ids:
                        qa_id_to_image[item['qa_id']] = item['image']
                        found_in_split += 1
                print(f"Found {found_in_split} needed images in {split_name}")
                
                if len(qa_id_to_image) == len(needed_qa_ids):
                    print("Found all needed images, stopping early")
                    break
                    
            except Exception as e:
                print(f"Error loading {split_name}: {e}")
    
    print(f"Created mapping for {len(qa_id_to_image)} images out of {len(needed_qa_ids)} needed")
    
    # 转换为与原始代码兼容的格式
    rows = []
    for item in data:
        qa_id = item['qa_id']
        
        # 从数据集获取对应的图像
        image = qa_id_to_image.get(qa_id)
        if image is None:
            print(f"Warning: No image found for qa_id {qa_id}")
            continue
            
        # 处理不同格式的图像数据
        if hasattr(image, 'save'):  # PIL图像
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='JPEG')
            img_bytes = img_byte_arr.getvalue()
        elif isinstance(image, dict) and 'bytes' in image:  # 已经是bytes格式
            img_bytes = image['bytes']
        else:
            print(f"Warning: Unknown image format for qa_id {qa_id}")
            continue
        
        # 处理questionA和answerA
        if 'questionA' in item and 'answerA' in item:
            row_a = {
                "qa_id": f"{qa_id}_A",
                "question": item['questionA'],
                "gt": item['answerA'],
                "image": {"bytes": img_bytes},  # 与原始数据集格式兼容
                "dataset": "json"
            }
            rows.append(row_a)
        
        # 处理questionB和answerB
        if 'questionB' in item and 'answerB' in item:
            row_b = {
                "qa_id": f"{qa_id}_B", 
                "question": item['questionB'],
                "gt": item['answerB'],
                "image": {"bytes": img_bytes},  # 与原始数据集格式兼容
                "dataset": "json"
            }
            rows.append(row_b)
    
    # 转换为polars DataFrame
    df = pl.DataFrame(rows)
    print(f"Converted to {len(df)} question-answer pairs with images")
    return df

df = load_json_dataset()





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
            model=vl_model,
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
            model=vl_model,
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
        model=l_model,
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
    output_file = os.path.join(batch_folder, f"{l_model}_{vl_model}_results.parquet")

    # Create the batch folder if it doesn't exist
    if not os.path.exists(batch_folder):
        os.makedirs(batch_folder)

    # Process each row in the dataframe
    for i, row in enumerate(df.iter_rows(named=True)):
        qa_id = row["qa_id"]
        image_data = row["image"]["bytes"] if "image" in row else None
        question = row["question"]
        ground_truth = row.get("gt", "")

        if not image_data:
            print(f"Skipping qa_id {qa_id} due to missing image data.")
            continue

        try:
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
# 请将以下代码粘贴到步骤1代码后

## 步骤2:创建 tools 数组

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
