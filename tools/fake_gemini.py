"""Stand-in for the Gemini API, for emulator tests only: python tools/fake_gemini.py [port]

It checks the request the app sends and returns a fixed meal. It says nothing about recognition accuracy.
"""
import base64
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


def item(name, query, grams, low, high, kcal, protein, carbs, fat):
    return dict(name=name, search_query=query, grams=grams, grams_low=low, grams_high=high, kcal_per_100g=kcal,
                protein_per_100g=protein, carbs_per_100g=carbs, fat_per_100g=fat)


MEAL = dict(is_food=True, dish_name="Chicken curry with rice", items=[
    item("Basmati rice", "rice, white, cooked", 200, 150, 260, 130, 2.7, 28, 0.3),
    item("Chicken curry", "chicken curry", 250, 190, 330, 130, 10, 6, 7),
    item("House chutney", "zorblat relish", 30, 15, 45, 90, 1, 20, 1),
])


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text, image = body["input"]
        jpeg = base64.b64decode(image["data"])
        checks = dict(path=self.path == "/v1beta/interactions", key=bool(self.headers.get("x-goog-api-key")),
                      store_off=body["store"] is False, jpeg=jpeg[:2] == b"\xff\xd8", no_exif=b"Exif" not in jpeg,
                      schema="schema" in body["response_format"])
        note = "adds:" in text["text"]
        print(json.dumps(dict(checks=checks, model=body["model"], bytes=len(jpeg), note=note)), flush=True)
        meal = json.loads(json.dumps(MEAL))
        if note:
            for entry in meal["items"]:
                for field in ("grams", "grams_low", "grams_high"):
                    entry[field] /= 2
        ok = all(checks.values())
        reply = dict(status="completed", steps=[dict(type="model_output", content=[dict(type="text", text=json.dumps(meal))])]) \
            if ok else dict(error=dict(message=f"fake server rejected the request: {checks}"))
        data = json.dumps(reply).encode()
        self.send_response(200 if ok else 400)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8099), Handler).serve_forever()
