import pandas as pd
from ..utils import get_llm_base_url
from openai import OpenAI
import requests
import time

model_real_name = {
    "deepseek": "deepseek-chat",
}

class ICLMethod:
    def __init__(self, args):
        """
        Initialize the DirectMethod with OpenAI API credentials and model parameters.

        Args:
            api_key (str): OpenAI API key.
            model (str): OpenAI model to use (default: "text-davinci-003").
            max_tokens (int): Maximum tokens for the response (default: 50).
        """
        self.api_key = args.api_key
        self.model = model_real_name[args.llm_model]
        self.max_tokens = args.max_tokens

        self.base_url = get_llm_base_url(args)

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        self.temperature = args.temperature if hasattr(args, 'temperature') else 0.7

        self.labels = args.labels

    def train(self, data, args, test_data=None):
        """
        Train the ICL model with the provided data.

        Args:
            data (pd.DataFrame): DataFrame containing a 'text' column with input text.

        Returns:
            None
        """
        if "text" not in data.columns:
            raise ValueError("DataFrame must contain a 'text' column.")

        # In ICL, we typically do not train a model but rather use in-context examples.
        # Here, we can just ensure that the data is ready for inference.
        self.train_data = data[["text", "label_text"]].copy()

    def evaluate(self, data, args, is_train=False):
        """
        Infer labels for input text using OpenAI API.

        Args:
            df (pd.DataFrame): DataFrame containing a 'text' column with input text.

        Returns:
            pd.DataFrame: DataFrame with an additional 'prediction' column.
        """
    
        if "text" not in data.columns:
            raise ValueError("DataFrame must contain a 'text' column.")

        inferred_labels = []
            
        for text in data["text"]:
            # 均匀抽样每个 label_text 2 个样本
            examples = (
                self.train_data.groupby("label_text").apply(
                    lambda x: x.sample(n=min(2, len(x)), random_state=42),
                    include_groups=False,
                )
                .reset_index(drop=True)
            )
            prompt = f"""
            You are a helpful assistant that classifies text into predefined labels.
                        
            The text for classification: '{text}'.

            The labels: {self.labels}.

            The reference examples are as follows:
            {examples.to_dict(orient='records')}

            Answer with one label and NO OTHER WORDS, the label should be EXACTLY the ones provided to you:"""
            
            label = self.call_llm(prompt)
            inferred_labels.append(label)

        data = data.copy()
        data["prediction"] = inferred_labels

        return data
    
    def call_llm(self, prompt):
        while True:
            try:    
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant"},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    stream=False
                )
                return response.choices[0].message.content.strip()
            except requests.exceptions.RequestException as e:
                print("[WARN] API error, retrying in 3s...", e)
                time.sleep(3)