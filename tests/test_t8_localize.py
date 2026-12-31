"""Source conversion is offline, data only, with no tracking of service credentials."""
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys

from tools import localize_magi as bridge


def example(kind="refs",**kwargs):
    field=dict(prompt="小狐狸跑向飞行员",seed=2349,duration=5,resolution="1080p",
               aspect_ratio="16:9",generate_audio=True)
    nodes={"31":{"class_type":next(x for x,y in bridge.TYPES.items()if y==kind),"inputs":field}}
    for n,(cls,key,name) in enumerate((("LoadImage","image","aviator.jpg"),("LoadImage","image","fox.jpg"),
                                      ("LoadVideo","file","motion.mp4"),("LoadAudio","audio","sound.wav")),1):
        nodes[str(n)]={"class_type":cls,"inputs":{key:name}}
    if kind=="refs":
        field.update(prompt="@Image2向@Image1跑来，步伐参考@Video1，背景声为@Audio1",
                     reference_images={"image_10":["2",0],"image_3":["1",0]},audio_5=["4",0])
        field["reference_videos.video_4"]=["3",0]
    if kind=="frame":field["first_frame"]=["1",0]
    field.update(kwargs)
    return nodes


class TestConvert(TestCase):
    def test_native_rates_follow_the_decoder(self):
        from backend.t8_rate import RATES
        self.assertEqual(bridge.FPS_CHOICES, RATES)
        for rate in RATES:
            with self.subTest(rate=rate):
                _, api = bridge.build(example("text"), fps=rate)
                self.assertEqual(api["4"]["inputs"]["fps"], rate)
                self.assertEqual(api["6"]["inputs"]["fps"], ["5", 4])

    def test_public_graph(self):
        for mode,audio in (("text",True),("frame",False),("refs",True)):
            d=example(mode,generate_audio=audio)
            d["31"]["inputs"]["api_key_comfy_org"]="CREDENTIAL_REMOVED"
            d["24"]={"class_type":"ExtraNetworkService","inputs":{"something":"CREDENTIAL_REMOVED"}}
            for model in ("int4","fitq"):
                scene,api=bridge.build({"prompt":d},size="848x480",model=model)
                self.assertNotIn("CREDENTIAL_REMOVED",json.dumps([scene,api]))
                self.assertEqual(api["2"]["inputs"]["model"],bridge.MODELS[model])
                self.assertEqual(api["22"]["inputs"]["strength"],0.)
                self.assertTrue(all(n["class_type"]not in bridge.TYPES for n in api.values()))
                args=api["4"]["inputs"]
                self.assertEqual((args["steps"],args["width"],args["height"],args["seed"]),(8,848,480,2349))
                self.assertEqual(args["seconds"],5.)
                self.assertEqual(args["acceleration"],"full")
                self.assertEqual("audio"in api["6"]["inputs"],audio)
                self.assertEqual("29"in api,audio)
                self.assertEqual("first_frame"in args,mode=="frame")
                self.assertEqual("ref_latents"in args,mode=="refs")
                if mode=="refs":
                    u=api["11"]["inputs"]
                    self.assertEqual(api["3"]["inputs"]["text"],["11",1])
                    for n in ("2","19"):self.assertEqual(api[n]["inputs"]["references"],["11",0])
                    self.assertEqual([u[k]for k in ("image_3","image_10","video_4","audio_5")],
                                     [[str(j),0] for j in (100,101,102,103)])
                    self.assertEqual(api["2"]["inputs"]["vision_cache"],["30",0])
                    self.assertEqual(u["prompt"],d["31"]["inputs"]["prompt"])
                nodes={n["id"]:n for n in scene["nodes"]}
                for a,b in combinations(nodes.values(),2):
                    self.assertTrue(any(a["pos"][i]>=b["pos"][i]+b["size"][i]+15 or
                                        b["pos"][i]>=a["pos"][i]+a["size"][i]+15 for i in range(2)))
                for link,origin,index,dest,sock,kind in scene["links"]:
                    output=nodes[origin]["outputs"][index]
                    self.assertIn(link,output["links"])
                    port=nodes[dest]["inputs"][sock]
                    self.assertEqual(port["link"],link)
                    self.assertEqual(port["type"],"*" if nodes[dest]["type"]=="PreviewAny" else kind)
                    self.assertEqual(api[str(dest)]["inputs"][port["name"]],[str(origin),index])

    def test_canvas(self):
        main=dict(id=31,type="Magi2ReferenceToVideoApi",inputs=[{"name":"reference_images.image_1","link":9}],
                  widgets_values=["@Image1 转身",4,"1:1","1080p",False,42,"fixed"])
        node=dict(id=5,type="LoadImage",widgets_values=["fox.jpg","image"])
        source={"nodes":[node,main],"links":[[9,5,0,31,0,"IMAGE"]]}
        v=bridge.parse(source)
        self.assertEqual(v["media"],{"image_1":"fox.jpg"})
        self.assertFalse(v["sound"])
        source["links"]=[dict(id=9,origin_id=5,origin_slot=0,target_id=31,target_slot=0)]
        self.assertEqual(bridge.parse(source),v)
        source["links"][0]["origin_slot"]=1
        with self.assertRaises(ValueError):bridge.parse(source)

    def test_refuse_silent_changes(self):
        for doc in (example("frame",last_frame=["2",0]),example("frame",aspect_ratio="auto"),
                    example("refs",audio_6=["4",0]),example("text",prompt=["1",0]),
                    example("refs",audio_5=["3",0]),example("refs",image_3=["2",0]),
                    example("text",seed=True),example("text",duration=48)):
            with self.assertRaises(ValueError):bridge.parse(doc)
        base=example()
        base["4"]["inputs"]["audio"]="../other.wav"
        with self.assertRaises(ValueError):bridge.parse(base)
        base["4"]["inputs"]["audio"]="https://example.com/audio.wav"
        with self.assertRaises(ValueError):bridge.parse(base)
        self.assertEqual(bridge.parse(example("frame",aspect_ratio="auto"),size="640x352")["height"],352)
        for s in ("1960x1080","2560x1440","16x32","x"):
            with self.assertRaises(ValueError):bridge.parse(example(),size=s)

    def test_command(self):
        with TemporaryDirectory()as d:
            input_file=Path(d)/"input.json"
            data=json.dumps(example())
            input_file.write_text(data)
            output=Path(d)/"local.json"
            with patch.object(sys,"argv",["localize_magi",str(input_file),str(output),"--size","640x352"]):
                bridge.main()
                self.assertTrue(output.exists())
                companion=output.with_name("local_api.json")
                self.assertEqual(json.loads(companion.read_text(encoding="utf8"))["4"]["inputs"]["width"],640)
                with self.assertRaises(SystemExit):bridge.main()
                self.assertEqual(input_file.read_text(),data)
