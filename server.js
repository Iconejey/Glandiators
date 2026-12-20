const Server = require('nolib/backend/server');

const server = new Server(9010, __dirname, srv => {
	srv.useLogs();
	srv.useHTML();
});
