from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextStreamer
from torch import float16, no_grad
from typing import TypedDict, List
from sys import exit

class HintDICT(TypedDict):
    role:str
    content:str

model_path:str =  "hf-models/phi-4-mini-instruct"

quantize_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=quantize_config,
    device_map="auto"
)

# Result behaviour configuration
model.generation_config.do_sample=True
model.generation_config.temperature=0.8
model.generation_config.top_p=0.9

# cli-chatbot implementation
print("""What's in your mind
QUIT to exit""")
def chatbot() -> None:
    
    messages:List[HintDICT] = [
        {"role":"system","content":"You are a calm, reasonable and helpful assistant."},
        {"role":"user","content":""}
    ]

    user_input = input("You: ").strip()
    if user_input.lower() in ["quit","exit"]:
        print("Exiting the program.")
        exit()
    messages[1]["content"] = user_input

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_tensors = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Typing effect
    streamer = TextStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )
    print("Bot: ",end="", flush=True)
    
    with no_grad():
        model.generate(
            **input_tensors,
            max_new_tokens=2048,
            streamer=streamer
        )
if __name__ == "__main__":
    while True:
        try:
            chatbot()
        except KeyboardInterrupt:
            print("\nExiting the program.")
            exit()
