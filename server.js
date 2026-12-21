const Server = require('nolib/backend/server');

const server = new Server(8012, __dirname, srv => {
	srv.useLogs();
	srv.useHTML();
});
