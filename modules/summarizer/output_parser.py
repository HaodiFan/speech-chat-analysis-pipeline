from langchain.output_parsers import PydanticOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import List


class TranscriptDescription(BaseModel):
    field: List[str] = Field(
        description='整段Transcript中包含的领域。如果整段文字中包含多个领域的信息则返回包含多个领域的List, 如果整段文字只关于一个领域，则返回只包含该领域一个元素的List'
    )
    opinions: List[str] = Field(
        description='整段Transcript的观点，一个观点通常是一句话.如果整段文字有多个观点返回包含多个观点的List，如果整段文字只有一个观点返回只包含该观点一个元素的List',
    )
    keywords: List[str] = Field(
        description='假如你是一个没有任何该Transcript领域背景知识的读者，列出你需要背景知识才能理解的关键词。返回一个List，如果没有返回空列表。'
    )


class TranscriptAngle(BaseModel):
    field: str = Field(
        description='整段Transcript中包含的领域.'
    )
    angles: List[str] = Field(
        description='对于本段Transcript的该领域，归纳总结该段Transcript时需要关注的角度。返回一个包含关注角度的列表。'
    )
    questions: List[str] = Field(
        description='对于本段Transcript的总结，为了更好地从Transcript原文中获取信息，请根据该领域和关注的角度归纳出一些问题。返回一个包含问题的列表'
    )


class TranscriptAngles(BaseModel):
    transcriptAngles: List[TranscriptAngle] = Field(
        description='当前Transcript可能包含一个或者多个主题，一个主题对应一组TranscriptAngle. '
    )


class QAPair(BaseModel):
    question: str = Field(
        description='对Transcript的提问的问题。'
    )
    answer: str = Field(
        description='基于Transcript对于该问题的回答。'
    )


class QAPairs(BaseModel):
    QApairs: List[QAPair] = Field(
        description='包含所有问题和对应回答的组合的列表。'
    )


class FixedTranscript(BaseModel):
    FixedTranscript: str = Field(
        description='修正过后的音频Transcript.'
    )


if __name__ == "__main__":
    parser = PydanticOutputParser(pydantic_object=TranscriptAngles)
    print(parser.get_format_instructions())
    string = """[
  {
    "field": "股市",
    "angles": ["近期走势", "芯片股回调", "英伟达等个股波动", "经济数据影响", "大盘停滞或小幅回调", "个股走势"],
    "questions": ["英伟达股价跳水原因", "芯片股普遍下跌原因", "CPI、PPI和非农报告对市场的影响", "3月GTC大会前英伟达股价走势", "苹果和谷歌等个股的避险性质", "下周二CPI数据对市场的影响", "AMD、台积电和DocuSign等个股走势"],
    "required": ["field", "angles", "questions"]
  }
]"""
    import json

    res = json.loads(string)
    parser.parse(string)
