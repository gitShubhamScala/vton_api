"""
URL configuration for VTON app
"""
from django.urls import path
from . import views

urlpatterns = [
    path('tryon/', views.TryOnAPIView.as_view(), name='tryon'),
    path('progress/', views.TryOnProgressAPIView.as_view(), name='progress'),
    path('health/', views.HealthCheckView.as_view(), name='health'),
]



