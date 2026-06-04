# Frontend image: build the Vite bundle, serve it with nginx, and reverse-proxy
# /api/* to the api service so the SPA's relative API calls work in production.
FROM node:20-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build

FROM nginx:alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
