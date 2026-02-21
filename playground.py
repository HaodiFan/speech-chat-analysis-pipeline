# coding=utf-8`
# """API TEST"""
import requests

# transcript = '确实，有两种完全不同的看法，一种看法是认为，这个行业。产品技术的更新迭代非常快，就是企业要建立长久的竞争优势，非常困难。另外一种看法，就是说，这个行业里面的一个，很多产品形态，它有网络效益，其实企业可以建立很强的这个壁垒。这两种看法是网年效反的。您怎么看这个问题的？这两种？权：网东：有道理，但是。最有道理的一点，智联的模式都没有，都没有去说。这个互联网，最重要的是，真正的能站在用户的角落考虑问题，这才是他真正的臂垒，会得来好的汇报，就像你雪球一样，比，如果没有站在用户的角度来说，你尽量不可能生存，所以，这就是你的最大的优势，那我们再说一个行业，是说新能源这个行业，这个就是比较符合干摩车的产品，技术，不停地升级、点代，这个特征是比较明显的。那这个东西，对这个行业的长期的股东回报，它是怎么一种关系呢？绝大部分，这种产品，更异，新、换代、立案，最终带来回报，都是给了消费者，也不是给了股东，一，就是说，你认为这样的行业长期，其实股东回报是有限的，是这个意思吧？都有些，那你会投资这样的行业吗？商务年跟三、五十年，是不同的概念，那你的意思是说，你三、五年也许会投资，三、五十年就不会投资？那？当然，那么，你有办法，现在确定，现在是第一年，还是第三年的，第五年，现在可能刚开始，那么，你就认为，从三、五十年来说，这个行业没什么投资价值，是于什么？三、五十年。第一个，我不能评判，第二个，如果我从历史的角度来看，悲头的价子，用所有的技术、创已机，所有的企业，做到，最后，带来回报，都是消费者，这这件市场经济的，真正的、人类社会的，对，这个互联。'
# API0
# url = 'http://localhost:62660/get_asr_result'
# files = {'file': open(r'W:\ccxi\auto_chitchat_analysis\src\demo_speech_2.wav', 'rb')}  # 假设要上传的文件名为example.wav
# response = requests.post(url, files=files)
# print(response.json())

# API1
# url = 'http://localhost:62660/analyze_chitchat'
#
# data = {'batch_id': '123456', 'transcript': transcript}
#
# response = requests.post(url, data=data)
#
# print(response.json())
# API2
# url = 'http://localhost:62660/multiple_run_chat'
#
# data = {'batch_id': '123456',
#         'question': '总结一下',
#         'transcript': transcript}
#
# response = requests.post(url, data=data)
# print(response.json())
"""ASR test"""
from modules.asr_utils.asr_main import ASR
ins = ASR()
res = ins.asr_bulk(r"W:\ccxi\whisper_explore\中铁六局访谈20230322.m4a")