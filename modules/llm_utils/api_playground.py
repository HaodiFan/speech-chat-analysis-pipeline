from langchain_zhipu import ChatZhipuAI

"""Chat model test"""
llm = ChatZhipuAI(model_name="chatglm_turbo", zhipuai_api_key="xxxxxxx")
res = llm.invoke('Teach me math please')
