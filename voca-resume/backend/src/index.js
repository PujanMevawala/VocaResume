import Fastify from 'fastify';

const server = Fastify({ logger: true });

server.get('/health', async () => ({ status: 'ok' }));

const port = process.env.PORT || 3000;

server.listen({ port, host: '0.0.0.0' })
    .then(() => {
        // eslint-disable-next-line no-console
        console.log(`Backend listening on port ${port}`);
    })
    .catch((err) => {
        server.log.error(err);
        process.exit(1);
    });
