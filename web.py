from flask import Flask, render_template_string

app=Flask(__name__)

INDEX_HTML = '''
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Flask Image Demo</title>
</head>
<body>
  <h2>這兩張圖片展示</h2>
  
    <img src="/static/a8.png" alt="a8.png" width="320px">
  
    <img src="/static/a9.png" alt="a9.png" width="320px">
  
</body>
</html>
'''

@app.route('/')
def index():
    imges=['a9.png','a8.png']
    return render_template_string(INDEX_HTML, imges=imges)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)