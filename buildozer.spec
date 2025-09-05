[app]
title = MorphCam
package.name = morphcam
package.domain = org.example
source.dir = .
source.include_exts = py,png,jpg,kv,atlas,gif,txt,caffemodel
version = 0.1
requirements = python3,kivy==2.1.0,pillow,opencv,numpy,pyjnius,android
orientation = portrait

[android]
android.permissions = CAMERA,INTERNET
android.archs = arm64-v8a
android.minapi = 21
android.target_sdk_version = 33
fullscreen = 0
android.accept_sdk_license = True
android.enable_androidx = True

[buildozer]
log_level = 2
warn_on_root = 1